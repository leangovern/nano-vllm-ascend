#include <nds_aiv.h>
#include <ctrl.h>
#include <page_cache.h>
#include <vector>
#include <acl/acl.h>
#include "shmem.h"
#include "shmemi_host_common.h"
#include "read-write_kernel.h"
#include <pthread.h>

// ============================================================================
// NDS 优化版（2026-07-27）
// 1. 补齐 nds_batch_write（原为空头实现，UMM 只能逐条 single_write 模拟，
//    一个 28MB 块 = 3584 次 8KB 单写，每次全设备同步 + malloc/free + stdout，
//    是写路径慢的根源）
// 2. d_iovecs / deviceDump 设备缓冲区改为按需增长的静态缓存，不再每次
//    malloc/free（库本身无 unregister/free 语义，缓存安全；单客户端单线程
//    调用，若未来多线程并发需加锁）
// 3. 每次 IO 的 stdout 计时打印默认关闭，需要时编译加 -DNDS_IO_TIMING 打开
// ============================================================================

const char* const ctrls_paths[] = {"/dev/libnvm_helper0"};

// ---- 设备缓冲区缓存（文件作用域） ----
static void*  s_d_iovecs     = nullptr;
static size_t s_d_iovecs_cap = 0;
static uint8_t* s_device_dump = nullptr;

static void* get_cached_iovec_buf(size_t bytes)
{
    if (bytes > s_d_iovecs_cap) {
        if (s_d_iovecs) {
            aclrtFree(s_d_iovecs);
            s_d_iovecs = nullptr;
        }
        size_t new_cap = bytes * 2;                 // 留余量，减少重复增长
        if (aclrtMalloc(&s_d_iovecs, new_cap, ACL_MEM_MALLOC_HUGE_ONLY) != 0) {
            std::cerr << "d_iovecs aclrtMalloc 失败" << std::endl;
            s_d_iovecs_cap = 0;
            return nullptr;
        }
        s_d_iovecs_cap = new_cap;
    }
    return s_d_iovecs;
}

static uint8_t* get_cached_dump_buf(void)
{
    if (!s_device_dump) {
        if (aclrtMalloc(reinterpret_cast<void**>(&s_device_dump), 256,
                        ACL_MEM_MALLOC_HUGE_FIRST) != 0) {
            std::cerr << "deviceDump aclrtMalloc 失败" << std::endl;
            return nullptr;
        }
    }
    return s_device_dump;
}

struct NDS::Impl {
    size_t m_coreNum {0};
    uint32_t m_deviceId {0};
    aclrtStream m_stream {nullptr};
    std::vector<Controller*> m_ctrls;
    page_cache_t m_h_pc;
};

NDS &NDS::Instance() noexcept
{
    static NDS instance;
    return instance;
}

NDS::NDS() : m_impl(new Impl()) {}
NDS::~NDS() { delete m_impl; }

void NDS::nds_init(uint32_t deviceId, size_t queueDepth, size_t coreNum, uint64_t page_size, uint64_t max_page_num)
{
    int status = 0;
    queueDepth = 1024;
    page_size = 4096 * 2;
    status = aclInit(nullptr);
    status = aclrtSetDevice(deviceId);
    status = aclrtCreateStream(&m_impl->m_stream);
    if (status)
    {
        printf("init failed, error: status\n");
    }

    for (size_t i = 0 ; i < 1/*settings.n_ctrls*/; i++)
    {
        auto ctrl = new Controller(ctrls_paths[i], 1/*settings.nvmNamespace*/, deviceId, queueDepth, coreNum/*settings.numQueues*/);
        m_impl->m_ctrls.push_back(ctrl);
    }
    m_impl->m_coreNum = coreNum;
    m_impl->m_deviceId = deviceId;
    page_cache_t h_pc(page_size, max_page_num, deviceId, m_impl->m_ctrls[0][0]);
    m_impl->m_h_pc = h_pc;
    fflush(stderr);
    fflush(stdout);
}

void NDS::nds_uninit()
{
    for (size_t i = 0; i < m_impl->m_ctrls.size(); i++)
    {
        delete m_impl->m_ctrls[i];
    }
    // 缓存的设备缓冲区随进程退出由 ACL 统一回收，保持与库"无 free"语义一致
}

void NDS::nds_register(void* dev_mem, uint64_t aligned_read_size)
{
    m_impl->m_h_pc.register_npu_segment(dev_mem, aligned_read_size);
}

void NDS::nds_single_write(void* vaddr, uint64_t bytes, uint64_t f_offset)
{
    uint64_t prp_idx = 0;
    if (!m_impl->m_h_pc.find_segment_by_vaddr(vaddr, bytes, prp_idx)) {
        std::cerr << "[Write Error] 地址不在任何NPU段中: " << vaddr << std::endl;
    }

    uint8_t *deviceDump{nullptr};
    int status = ACLSHMEM_SUCCESS;
#if defined(ENABLE_ASCENDC_DUMP)
    status = aclrtMalloc(reinterpret_cast<void **>(&deviceDump), ALL_DUMPSIZE, ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != 0) {
        std::cerr << "aclrtMalloc 失败" << std::endl;
        return;
    }
#else
    deviceDump = get_cached_dump_buf();
    if (!deviceDump) return;
#endif

#ifdef NDS_IO_TIMING
    auto start = std::chrono::steady_clock::now();
#endif
    page_cache_d_t* d_pc = (page_cache_d_t*) (m_impl->m_h_pc.d_pc_ptr);
    readwrite_demo(m_impl->m_coreNum, m_impl->m_stream, (uint8_t*)(m_impl->m_ctrls[0]->d_ctrl_ptr), (uint8_t*)d_pc, prp_idx, bytes,
                1/*settings.accessType*/, f_offset, deviceDump);
    status = aclrtSynchronizeDevice();
    if (status != 0) {
        std::cerr << "aclrtSynchronizeDevice同步失败" << std::endl;
        return;
    }
#ifdef NDS_IO_TIMING
    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout << "duration time = " << std::dec << duration.count() << std::endl;
#endif
#if defined(ENABLE_ASCENDC_DUMP)
    Adx::AdumpPrintWorkSpace(deviceDump, ALL_DUMPSIZE, m_impl->m_stream, "test");
    status = aclrtFree(deviceDump);
    if (status != 0) {
        std::cerr << "deviceDump aclrtFree 失败" << std::endl;
    }
#endif
}

void NDS::nds_single_read(void* vaddr, uint64_t bytes, uint64_t f_offset)
{
    uint64_t prp_idx = 0;
    if (!m_impl->m_h_pc.find_segment_by_vaddr(vaddr, bytes, prp_idx)) {
        std::cerr << "[Read Error] 地址不在任何NPU段中: " << vaddr << std::endl;
    }

    uint8_t *deviceDump{nullptr};
    int status = ACLSHMEM_SUCCESS;
#if defined(ENABLE_ASCENDC_DUMP)
    status = aclrtMalloc(reinterpret_cast<void **>(&deviceDump), ALL_DUMPSIZE, ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != 0) {
        std::cerr << "deviceDump aclrtMalloc 失败" << std::endl;
        return;
    }
#else
    deviceDump = get_cached_dump_buf();
    if (!deviceDump) return;
#endif
#ifdef NDS_IO_TIMING
    auto start = std::chrono::steady_clock::now();
#endif
    page_cache_d_t* d_pc = (page_cache_d_t*) (m_impl->m_h_pc.d_pc_ptr);
    readwrite_demo(m_impl->m_coreNum, m_impl->m_stream, (uint8_t*)(m_impl->m_ctrls[0]->d_ctrl_ptr), (uint8_t*)d_pc, prp_idx, bytes,
                0/*settings.accessType*/, f_offset, deviceDump);
    status = aclrtSynchronizeDevice();
    if (status != 0) {
        std::cerr << "aclrtSynchronizeDevice同步失败" << std::endl;
        return;
    }
#ifdef NDS_IO_TIMING
    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout << "duration time = " << std::dec << duration.count() << std::endl;
#endif
#if defined(ENABLE_ASCENDC_DUMP)
    Adx::AdumpPrintWorkSpace(deviceDump, ALL_DUMPSIZE, m_impl->m_stream, "test");
    status = aclrtFree(deviceDump);
    if (status != 0) {
        std::cerr << "deviceDump aclrtFree 失败" << std::endl;
    }
#endif
}

void NDS::nds_batch_write(IOVec* iovecs, size_t n_iov)
{
    // 与 nds_batch_read 同构：翻译 prp_idx → H2D 拷贝 IOVec_d → 一次 batch kernel
    // accessType: 读 0 / 写 1（对照 nds_single_write 传 1）
    std::vector<IOVec_d> h_iovecs;
    h_iovecs.reserve(n_iov);
    for (size_t i = 0; i < n_iov; i++) {
        uint64_t prp_idx = 0;
        if (!m_impl->m_h_pc.find_segment_by_vaddr(iovecs[i].vaddr, iovecs[i].length, prp_idx)) {
            std::cerr << "[Write Error] 地址不在任何NPU段中: " << iovecs[i].vaddr << std::endl;
            continue;
        }
        h_iovecs.push_back({prp_idx, iovecs[i].length, iovecs[i].offset});
    }
    if (h_iovecs.empty()) return;

    size_t n = h_iovecs.size();
    void* d_iovecs = get_cached_iovec_buf(sizeof(IOVec_d) * n);
    if (!d_iovecs) return;
    auto ret = aclrtMemcpy(d_iovecs, sizeof(IOVec_d) * n, h_iovecs.data(),
                           sizeof(IOVec_d) * n, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != 0) {
        std::cerr << "d_iovecs H2D 拷贝失败" << std::endl;
        return;
    }

    uint8_t *deviceDump{nullptr};
    int status = ACLSHMEM_SUCCESS;
#if defined(ENABLE_ASCENDC_DUMP)
    status = aclrtMalloc(reinterpret_cast<void **>(&deviceDump), ALL_DUMPSIZE, ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != 0) {
        std::cerr << "deviceDump aclrtMalloc 失败" << std::endl;
        return;
    }
#else
    deviceDump = get_cached_dump_buf();
    if (!deviceDump) return;
#endif

#ifdef NDS_IO_TIMING
    auto time2 = std::chrono::steady_clock::now();
#endif
    page_cache_d_t* d_pc = (page_cache_d_t*) (m_impl->m_h_pc.d_pc_ptr);
    readwrite_batch(m_impl->m_coreNum, m_impl->m_stream, (uint8_t*)(m_impl->m_ctrls[0]->d_ctrl_ptr), (uint8_t*)d_pc,
                    (uint8_t*)d_iovecs, n, 1 /*write*/, deviceDump);
    status = aclrtSynchronizeDevice();
    if (status != 0) {
        std::cerr << "aclrtSynchronizeDevice同步失败" << std::endl;
        return;
    }
#ifdef NDS_IO_TIMING
    auto time3 = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(time3 - time2);
    std::cout << "batch write (" << n << " iovs) duration time = " << std::dec << duration.count() << std::endl;
#endif
#if defined(ENABLE_ASCENDC_DUMP)
    Adx::AdumpPrintWorkSpace(deviceDump, ALL_DUMPSIZE, m_impl->m_stream, "test");
    status = aclrtFree(deviceDump);
    if (status != 0) {
        std::cerr << "deviceDump aclrtFree 失败" << std::endl;
    }
#endif
}

void NDS::nds_batch_read(IOVec* iovecs, size_t n_iov)
{
    std::vector<IOVec_d> h_iovecs;
    h_iovecs.reserve(n_iov);
    for (size_t i = 0; i < n_iov; i++) {
        uint64_t prp_idx = 0;
        if (!m_impl->m_h_pc.find_segment_by_vaddr(iovecs[i].vaddr, iovecs[i].length, prp_idx)) {
            std::cerr << "[Read Error] 地址不在任何NPU段中: " << iovecs[i].vaddr << std::endl;
            continue;
        }
        h_iovecs.push_back({prp_idx, iovecs[i].length, iovecs[i].offset});
    }
    if (h_iovecs.empty()) return;

    size_t n = h_iovecs.size();   // 注意：可能小于 n_iov（个别段翻译失败被跳过）
    void* d_iovecs = get_cached_iovec_buf(sizeof(IOVec_d) * n);
    if (!d_iovecs) return;
    auto ret = aclrtMemcpy(d_iovecs, sizeof(IOVec_d) * n, h_iovecs.data(),
                           sizeof(IOVec_d) * n, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != 0) {
        std::cerr << "d_iovecs H2D 拷贝失败" << std::endl;
        return;
    }

    uint8_t *deviceDump{nullptr};
    int status = ACLSHMEM_SUCCESS;
#if defined(ENABLE_ASCENDC_DUMP)
    status = aclrtMalloc(reinterpret_cast<void **>(&deviceDump), ALL_DUMPSIZE, ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != 0) {
        std::cerr << "deviceDump aclrtMalloc 失败" << std::endl;
        return;
    }
#else
    deviceDump = get_cached_dump_buf();
    if (!deviceDump) return;
#endif

#ifdef NDS_IO_TIMING
    auto time2 = std::chrono::steady_clock::now();
#endif
    page_cache_d_t* d_pc = (page_cache_d_t*) (m_impl->m_h_pc.d_pc_ptr);
    readwrite_batch(m_impl->m_coreNum, m_impl->m_stream, (uint8_t*)(m_impl->m_ctrls[0]->d_ctrl_ptr), (uint8_t*)d_pc,
                    (uint8_t*)d_iovecs, n, 0 /*read*/, deviceDump);
    status = aclrtSynchronizeDevice();
    if (status != 0) {
        std::cerr << "aclrtSynchronizeDevice同步失败" << std::endl;
        return;
    }
#ifdef NDS_IO_TIMING
    auto time3 = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(time3 - time2);
    std::cout << "batch read (" << n << " iovs) duration time = " << std::dec << duration.count() << std::endl;
#endif
#if defined(ENABLE_ASCENDC_DUMP)
    Adx::AdumpPrintWorkSpace(deviceDump, ALL_DUMPSIZE, m_impl->m_stream, "test");
    status = aclrtFree(deviceDump);
    if (status != 0) {
        std::cerr << "deviceDump aclrtFree 失败" << std::endl;
    }
#endif
}
