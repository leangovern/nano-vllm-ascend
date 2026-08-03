#include "kernel_operator.h"
#include "shmem.h"
#include "acl/acl.h"
#include "nvm_cmd.h"
#include "queue.h"
#include "ctrl.h"
#include "page_cache.h"

#if defined(ENABLE_ASCENDC_DUMP)
#include "debug.h"
#endif

// ============================================================================
// kernel 流水化优化版（2026-07-30）
//
// 背景：实测 64 块合一读 229376 条 8KB 命令，kernel total 3331.6ms，
//       其中 CqPoll 3193ms（96%）、SqEnqueue 仅 85ms（2.5%），
//       命令速率 6.9 万/s ≈ 0.5GB/s，远低于盘能力（6GB/s ≈ 73 万 cmd/s）。
//       定量归因：每条命令摊到 (cq_depth-1)/BATCH_SIZE = 1023/16 ≈ 64 次
//       CQ 全表扫描读，3193ms/229376/64 ≈ 217ns，正是一次 GM 读的延迟。
//
// 改动（共三处，其余逻辑与原版完全一致）：
// [改动1] cq_poll_all 扫描窗口从全表（1023 条）收缩到 reap_win=BATCH_SIZE
//         （128 条），窗口内相位不匹配条目 continue 跳过——容忍乱序完成，
//         不可 break（本硬件 CQ 完成乱序，break 在散列 LBA 场景死等，
//         2026-07-31 e5remap 507035 已实证，详见函数内注释）。
//         CqPoll 3193ms → ~150ms（20×），这是性能修复的核心。
// [改动2] BATCH_SIZE 16 → 128：每次 doorbell 前提交更多 SQE，
//         ring_sq_db（MMIO + MTE3 屏障）次数 ÷8，提交/收割节奏拉长，
//         盘在两次门铃之间始终有大把命令可吃（在飞水位抬高）。
// [改动3]（已撤回，保留说明）曾尝试 MAX_CID / MAX_QUEUE 2048 → 4096 以配合
//         host 侧 queueDepth=4096，但两张表是 kernel 栈上数组
//         （4096*4B + 4096*1B = 20KB），栈帧超 AIV 32KB 上限，编译报
//         "stack frame size exceeds limit"。故维持 2048 不变：
//         host queueDepth 保持 ≤2048（当前 1024，8MiB 水位已高于 4MiB
//         水位线）。若未来确需 4096 深队列，须把两张表搬到 __gm__ 显存
//         （host 分配后传入），不能放栈上。另注意：host 侧 queueDepth
//         超过 2048 时本处不改会数组越界。
//
// [改动4] cq_poll_window 乱序安全收割：head 只按连续完成前缀推进
//         （cq_seen_table 记账），根治乱序"洞跳过"死等（SIZES=4 实证）。
// [改动5] cid 上界检查：垃圾 CQ 条目 cid>MAX_CID 时越界读 UB → 507035，
//         库原版潜伏 bug，两处 cid 校验函数统一加界检。
// [改动6] cq_poll_window 连续 8 个洞提前退：主循环每条命令 poll 一次，
//         无条件扫满 128 格使每条摊 4.4µs、CqPoll 回 92%（性能回归）；
//         提前退把单轮扫描降到 ~9 格，安全性由 seen 记账机制保证。
//
// 验收标准：kernel_cpl_num / kernel total time ≥ 73 万 cmd/s
//           （8KB 条目 × 73 万 ≈ 6GB/s，打满盘）。
// ============================================================================

#define READ 0
#define WRITE 1
#define MIXED 2
#define VERIFY 3

#define BATCH_SIZE        128               // [改动2] 原值 16
#define CID_INVALID       0xFFFF
#define LOC_INVALID       0xFFFF

#define MAX_CID           2048
#define MAX_QUEUE         2048

typedef enum {
    CID_FREE        = 0,
    CID_SUBMITTED   = 1,
    CID_COMPLETED   = 2,
} cid_state_t;

ACLSHMEM_DEVICE uint16_t sq_cmd_gather(nvm_queue_t* sq, nvm_cmd_t* cmd) {
    uint32_t pos = sq->tail & (sq->qs_minus_1);
    uint64_t* queue_loc = (uint64_t*)(((nvm_cmd_t*)(sq->vaddr)) + pos);
    uint64_t* cmd_ = ((uint64_t*)(cmd->dword));
#pragma unroll
    for (uint32_t i = 0; i < 8; i++) {
        queue_loc[i] = cmd_[i];
    }
    sq->tail++;
    return pos;
}

ACLSHMEM_DEVICE __gm__ uint8_t* sq_enqueue(nvm_queue_t* sq) {
    uint32_t pos = sq->tail & (sq->qs_minus_1);
    __gm__ uint8_t* sq_vaddr_gm = (__gm__ uint8_t*)(sq->vaddr64);
    __gm__ uint8_t* queue_loc = (__gm__ uint8_t*)(((__gm__ nvm_cmd_t*)(sq_vaddr_gm)) + pos);
    return queue_loc;
}
ACLSHMEM_DEVICE void ring_sq_db(nvm_queue_t* sq) {
    uint32_t new_db = sq->tail & (sq->qs_minus_1);
    if (sq->db_64) {
        AscendC::LocalTensor<uint32_t> new_db_Tensor;
        new_db_Tensor.SetValue(0, new_db);
        AscendC::DataCopyExtParams copyParams{1, 1 * sizeof(uint32_t), 0, 0, 0};
        __gm__ uint32_t* gmDB = (__gm__ uint32_t*)(sq->db_64);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<uint32_t> dbGlobalTensor;
        dbGlobalTensor.SetGlobalBuffer(gmDB);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyPad(dbGlobalTensor, new_db_Tensor, copyParams);
        AscendC::PipeBarrier<PIPE_MTE3>();
        // AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        // AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}

ACLSHMEM_DEVICE void sq_update(nvm_queue_t* sq, cid_state_t* sq_state_table, uint64_t sqe_num, uint64_t& total_sq_update_num)
{
    while (sqe_num - total_sq_update_num > 0 && sq_state_table[(sq->head) & (sq->qs_minus_1)] == CID_COMPLETED) {
        total_sq_update_num++;
        sq->head = (++sq->head) & (sq->qs_minus_1);
    }
}

ACLSHMEM_DEVICE bool cq_cid_is_valid(uint16_t cid, uint32_t* cid_loc_table, cid_state_t* sq_state_table, uint32_t qs_minus_1)
{
    // [改动5] cid 上界检查：cid 取自 CQ 条目低 16bit（0~65535），陈旧/垃圾
    // 条目的 cid 可超过 MAX_CID——直接索引 cid_loc_table 是 UB 越界读，
    // 触发 "D-cache reads and writes data to the UB, bus returned non-zero"
    // → 507035 vector core exception（2026-07-31 SIZES=4 实证；库原版潜伏
    // bug，相位碰巧匹配垃圾条目时概率触发）。
    if (cid == CID_INVALID || cid >= MAX_CID) {
        return false;
    }

    uint32_t cid_loc = cid_loc_table[cid];

    if (cid_loc == LOC_INVALID || cid_loc > qs_minus_1 || sq_state_table[cid_loc] != CID_SUBMITTED) {
        return false;
    }

    cid_loc_table[cid] = LOC_INVALID;
    sq_state_table[cid_loc] = CID_COMPLETED;

    return true;
}

ACLSHMEM_DEVICE bool cq_cid_is_valid_printf(uint16_t cid, uint32_t* cid_loc_table, cid_state_t* sq_state_table, uint32_t qs_minus_1)
{
    if (cid == CID_INVALID || cid >= MAX_CID) {   // [改动5] 同 cq_cid_is_valid
        AscendC::printf("cid invalid, cid %d \n", cid);
        return false;
    }

    uint32_t cid_loc = cid_loc_table[cid];

    if (cid_loc == LOC_INVALID || cid_loc > qs_minus_1 || sq_state_table[cid_loc] != CID_SUBMITTED) {
        AscendC::printf("cid_loc invalid, qs_minus_1 %d, cid_loc %d , sq_state_table[cid_loc] %d \n", qs_minus_1, cid_loc, sq_state_table[cid_loc]);
        return false;
    }

    cid_loc_table[cid] = LOC_INVALID;
    sq_state_table[cid_loc] = CID_COMPLETED;

    return true;
}



ACLSHMEM_DEVICE uint32_t cq_poll_all(nvm_queue_t* cq, uint32_t* cid_loc_table, cid_state_t* sq_state_table, uint32_t& valid_loc) {
    uint32_t valid_cnt = 0;
    uint32_t head = cq->head;
    uint32_t loc_ori = head & (cq->qs_minus_1);
    __gm__ uint8_t* cq_vaddr_gm = (__gm__ uint8_t*)(cq->vaddr64);
    uint64_t cpl_entry_ori = (uint64_t)(&(((__gm__ nvm_cpl_t*)cq_vaddr_gm)[loc_ori]));

    // [改动1配套] 缓存失效窗口与单次收割窗口对齐：一轮 while 最多新提交
    // BATCH_SIZE 条，完成数不会超过它；只失效/扫描这个窗口即可。
    // nvm_cpl_t 16B，BATCH_SIZE 条 = BATCH_SIZE*16 B，折 cacheline 数：
    const uint32_t reap_win   = BATCH_SIZE;                       // 单次最多收割条目
    const uint32_t dcci_lines = (reap_win * 16 + 63) / 64;        // 128*16B = 2KB = 32 行
    // 回绕安全：head 靠近 CQ 尾部时分两段失效
    if (loc_ori + reap_win > cq->qs_minus_1 + 1) {
        uint32_t tail_entries = (cq->qs_minus_1 + 1) - loc_ori;
        dcci_cachelines((__gm__ uint8_t*)(cpl_entry_ori), (tail_entries * 16 + 63) / 64);
        dcci_cachelines(cq_vaddr_gm, ((reap_win - tail_entries) * 16 + 63) / 64);
    } else {
        dcci_cachelines((__gm__ uint8_t*)(cpl_entry_ori), dcci_lines);
    }

    bool is_valid = false;
    size_t i = 0;
    // [改动1] 只扫描收割窗口，且 phase 不匹配（=该条目尚未完成）立即 break，
    //         不再像原版一样固定扫满 cq->qs_minus_1（1023）条。
    for (i = 0; i < reap_win; i++) {
        uint32_t cur_head = head + i;
        uint32_t loc = cur_head & (cq->qs_minus_1);
        bool search_phase = ((~(cur_head >> cq->qs_log2)) & 0x01);

        uint32_t cpl_entry = ((__gm__ nvm_cpl_t*)cq_vaddr_gm)[loc].dword[3];
        uint16_t cq_raw_cid = (cpl_entry & 0x0000ffff);
        bool phase = (cpl_entry & 0x00010000) >> 16;
        uint16_t sct = (cpl_entry >> 17) & 0x7;
        uint16_t sc = (cpl_entry >> 25) & 0xff;
        if (sct != 0 || sc != 0) {
            AscendC::printf("ERROR: SCT=%d, SC=%d\n", sct, sc);
        }

        if (search_phase != phase) {
            // 该条目尚未完成：跳过而非 break。
            // 教训（2026-07-31 e5remap 崩溃 507035）：此硬件 CQ 完成是乱序的
            // （全表扫描 + sq_state_table 双重簿记的原设计意图即容忍乱序）。
            // 保序硬件上 break 正确，但本硬件 head 条目未就绪时其后条目可能
            // 已完成——break 会导致 cpl_cnt=0、head 永远不动、kernel 死等。
            // bench_io（连续 LBA）完成保序不触发；e5remap（gather 散落 slot，
            // LBA 乱跳）必现。代价：固定扫满 reap_win 窗口（128 条），
            // 仍比原版全表 1023 条省 8 倍。
            continue;
        }

        if (cq_cid_is_valid(cq_raw_cid, cid_loc_table, sq_state_table, cq->qs_minus_1)) {
            is_valid = true;
            valid_loc = loc;
            valid_cnt++;
            continue;
        } else {
            if (is_valid) {
                break;
            }
        }
    }
    return valid_cnt;
}

ACLSHMEM_DEVICE void cq_dequeue(nvm_queue_t* cq, uint32_t cpl_num, nvm_queue_t* sq);  // 前置声明

// ============================================================================
// [改动4] cq_poll_window：乱序安全的窗口收割（替代 cq_poll_all + cq_dequeue）
//
// 问题（2026-07-31 size 梯度实验锁定）：1/2 块（3584/7168 条）正常，
// 4 块（14336 条）kernel 必现死等。机制：乱序完成下，head 处条目未就绪
// （"洞"）而其后的条目已完成——旧语义 cq_dequeue(head += valid_cnt) 会
// 跳过洞推进 head；洞之后完成时已落在 head 身后、任何扫描都看不到它
// → 其 SQ 槽永远 SUBMITTED → tail 回绕到该槽时提交停摆 → 全体死等。
// 在飞越少洞越少（小 size 不触发），在飞近千时必现。
//
// 修法：head 只按「连续完成前缀」推进，洞永远不被跳过：
//   - 扫描窗口：相位匹配 + cid 校验通过的条目先记 cq_seen_table[loc]=1
//     （洞后面的完成也记账，cid/SQ 状态即时结算，不丢）；
//   - 前缀推进：从 head 起逐格消费 cq_seen，遇到洞就停——head 永不超过洞；
//   - 洞之后完成时，下一轮扫描见到它、记账，前缀一次性穿过它和它后面
//     所有已记账条目。乱序随便来，一条不丢、顺序不错。
// cq_seen 表与 SQ 侧 sq_state_table 对称，每次 kernel 启动清零；
// 在飞 < 一圈保证表项不会跨圈残留。栈占用 +2KB（MAX_QUEUE=2048）。
//
// 返回值：本轮新记账的完成数（供 total_cpl_num 统计）；
// head 推进与 CQ doorbell 已在函数内完成，调用方不要再 cq_dequeue。
// ============================================================================
ACLSHMEM_DEVICE uint32_t cq_poll_window(nvm_queue_t* cq, nvm_queue_t* sq,
                                        uint32_t* cid_loc_table, cid_state_t* sq_state_table,
                                        uint8_t* cq_seen_table) {
    uint32_t valid_cnt = 0;
    uint32_t head = cq->head;
    uint32_t loc_ori = head & (cq->qs_minus_1);
    __gm__ uint8_t* cq_vaddr_gm = (__gm__ uint8_t*)(cq->vaddr64);
    uint64_t cpl_entry_ori = (uint64_t)(&(((__gm__ nvm_cpl_t*)cq_vaddr_gm)[loc_ori]));

    const uint32_t reap_win   = BATCH_SIZE;
    // 回绕安全：head 靠近 CQ 尾部时分两段失效
    if (loc_ori + reap_win > cq->qs_minus_1 + 1) {
        uint32_t tail_entries = (cq->qs_minus_1 + 1) - loc_ori;
        dcci_cachelines((__gm__ uint8_t*)(cpl_entry_ori), (tail_entries * 16 + 63) / 64);
        dcci_cachelines(cq_vaddr_gm, ((reap_win - tail_entries) * 16 + 63) / 64);
    } else {
        dcci_cachelines((__gm__ uint8_t*)(cpl_entry_ori), (reap_win * 16 + 63) / 64);
    }

    // [改动6] 连续 MISS_LIMIT 个洞提前退（2026-07-31 性能回归修复）。
    // 背景：主循环每条命令调用一次本函数，若无条件扫满 reap_win=128 格，
    // 每条命令摊 128 格 GM 扫描 ≈ 4.4µs，CqPoll 占比重回 92%（实测
    // kernel 1107ms vs 提前退前 265ms）。提前退的安全性由 cq_seen 记账
    // 机制保证：本轮没扫到的完成不丢——head 只按连续前缀推进，洞不跳过，
    // 下一轮 poll（紧随而来）从同一 head 重扫，乱序完成落在洞后也会被
    // 后续轮次记账。稳态下完成紧跟提交，连续几个洞后面大概率真的没完成，
    // 扫了也是白扫；MISS_LIMIT=8 时平均扫 ~9 格 ≈ 0.3µs/轮。
    const uint32_t MISS_LIMIT = 8;
    uint32_t miss_run = 0;
    for (uint32_t i = 0; i < reap_win; i++) {
        uint32_t cur_head = head + i;
        uint32_t loc = cur_head & (cq->qs_minus_1);
        if (cq_seen_table[loc]) {
            miss_run = 0;             // 已记账（洞后已收）算命中，不算洞
            continue;
        }
        bool search_phase = ((~(cur_head >> cq->qs_log2)) & 0x01);
        uint32_t cpl_entry = ((__gm__ nvm_cpl_t*)cq_vaddr_gm)[loc].dword[3];
        uint16_t cq_raw_cid = (cpl_entry & 0x0000ffff);
        bool phase = (cpl_entry & 0x00010000) >> 16;
        uint16_t sct = (cpl_entry >> 17) & 0x7;
        uint16_t sc = (cpl_entry >> 25) & 0xff;
        if (sct != 0 || sc != 0) {
            AscendC::printf("ERROR: SCT=%d, SC=%d\n", sct, sc);
        }
        if (search_phase != phase) {
            if (++miss_run >= MISS_LIMIT) {
                break;                // 连续洞：后面的完成下轮再收，提前退
            }
            continue;                 // 未完成（洞或尚未到），不跳过、下轮再看
        }
        miss_run = 0;                 // 命中，重置连续洞计数
        if (cq_cid_is_valid(cq_raw_cid, cid_loc_table, sq_state_table, cq->qs_minus_1)) {
            cq_seen_table[loc] = 1;   // 记账：完成已确认，等连续前缀消费
            valid_cnt++;
        }
    }

    // 连续完成前缀推进：head 永远不超过洞
    uint32_t prefix = 0;
    while (cq_seen_table[(cq->head + prefix) & (cq->qs_minus_1)]) {
        cq_seen_table[(cq->head + prefix) & (cq->qs_minus_1)] = 0;
        prefix++;
    }
    if (prefix) {
        cq_dequeue(cq, prefix, sq);   // head += prefix + CQ doorbell
    }
    return valid_cnt;
}

ACLSHMEM_DEVICE uint32_t cq_poll_all_printf(nvm_queue_t* cq, uint32_t* cid_loc_table, cid_state_t* sq_state_table, uint32_t& valid_loc) {
    uint32_t valid_cnt = 0;
    uint32_t head = cq->head;
    uint32_t loc_ori = head & (cq->qs_minus_1);
    __gm__ uint8_t* cq_vaddr_gm = (__gm__ uint8_t*)(cq->vaddr64);
    uint64_t cpl_entry_ori = (uint64_t)(&(((__gm__ nvm_cpl_t*)cq_vaddr_gm)[loc_ori]));
    dcci_cachelines((__gm__ uint8_t*)(cpl_entry_ori), 8);
    // debug 专用：保留全表扫描语义，仅 stalled 诊断时触发，与性能路径无关
    bool is_valid = false;
    AscendC::printf("begin cq ----------------------------------------------------\n");
    size_t i = 0;
#pragma unroll
    for (i = 0; i < cq->qs_minus_1; i++) {
        uint32_t cur_head = head + i;
        uint32_t loc = cur_head & (cq->qs_minus_1);
        bool search_phase = ((~(cur_head >> cq->qs_log2)) & 0x01);

        __gm__ nvm_cpl_t* cpl = (__gm__ nvm_cpl_t*)cq_vaddr_gm;
        uint32_t cpl_entry = ((__gm__ nvm_cpl_t*)cq_vaddr_gm)[loc].dword[3];
        uint16_t cq_raw_cid = (cpl_entry & 0x0000ffff);
        bool phase = (cpl_entry & 0x00010000) >> 16;
        uint16_t sct = (cpl_entry >> 17) & 0x7;
        uint16_t sc = (cpl_entry >> 25) & 0xff;
        if (sct != 0 || sc != 0) {
            AscendC::printf("ERROR: SCT=%d, SC=%d\n", sct, sc);
        }

        AscendC::printf("cq_raw_cid %d , search_phase %d , phase %d\n", cq_raw_cid, search_phase, phase);

        if (search_phase != phase) {
            // break;
        }

        if (cq_cid_is_valid_printf(cq_raw_cid, cid_loc_table, sq_state_table, cq->qs_minus_1)) {
            is_valid = true;
            valid_loc = loc;
            valid_cnt++;
            continue;
        } else {
            if (is_valid) {
                break;
            }
        }
    }
    AscendC::printf("end cq ----------------------------------------------------\n");
    if (valid_cnt != 0)
    {
        AscendC::printf("valid_cnt %d\n", valid_cnt);
    }
    return valid_cnt;
}

ACLSHMEM_DEVICE void cq_dequeue(nvm_queue_t* cq, uint32_t cpl_num, nvm_queue_t* sq) {
    cq->head += cpl_num;
    uint32_t new_db = cq->head & (cq->qs_minus_1);
    if (cq->db_64)
    {
        AscendC::LocalTensor<uint32_t> new_db_Tensor;
        new_db_Tensor.SetValue(0, new_db);
        AscendC::DataCopyExtParams copyParams{1, 1 * sizeof(uint32_t), 0, 0, 0};
        __gm__ uint32_t* gmDB = (__gm__ uint32_t*)(cq->db_64);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<uint32_t> dbGlobalTensor;
        dbGlobalTensor.SetGlobalBuffer(gmDB);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyPad(dbGlobalTensor, new_db_Tensor, copyParams);
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}

ACLSHMEM_DEVICE static void nvm_cmd_header(__gm__ uint8_t* cmd, uint16_t cid, uint8_t opcode, uint32_t ns_id)
{
    *(__gm__ uint32_t*)(cmd) = ((uint32_t) cid << 16) | (0x00 << 14) | (0x00 << 8) | (opcode & 0x7f);
    *(__gm__ uint32_t*)(cmd + 4) = ns_id;
}

ACLSHMEM_DEVICE static void nvm_cmd_data_ptr(__gm__ uint8_t* cmd, uint64_t prp1, uint64_t prp2)
{
    uint32_t cmd0 = *(__gm__ uint32_t*)(cmd);
    *(__gm__ uint32_t*)cmd = cmd0 & (~( (0x03 << 14) | (0x03 << 8) ));
    *(__gm__ uint32_t*)(cmd + 24) = (uint32_t) prp1;
    *(__gm__ uint32_t*)(cmd + 28) = (uint32_t) (prp1 >> 32UL);
    *(__gm__ uint32_t*)(cmd + 32) = (uint32_t) prp2;
    *(__gm__ uint32_t*)(cmd + 36) = (uint32_t) (prp2 >> 32UL);
}

ACLSHMEM_DEVICE static void nvm_cmd_rw_blks(__gm__ uint8_t* cmd, uint64_t start_lba, uint16_t n_blks)
{
    *(__gm__ uint32_t*)(cmd + 40) = start_lba;
    *(__gm__ uint32_t*)(cmd + 44) = start_lba >> 32;
    uint32_t cmd12 = *(__gm__ uint32_t*)(cmd + 48);
    *(__gm__ uint32_t*)(cmd + 48) = (cmd12 & 0xffff0000) | ((n_blks - 1) & 0xffff);
}

ACLSHMEM_DEVICE void  access_data(__gm__ page_cache_d_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks,
                                    uint64_t prp_idx, uint32_t n_reqs, uint64_t cid_offset, uint32_t access_type) {
    int64_t ration50 = 50.0;
    uint64_t cur_prp_idx = 0;
    uint64_t sqe_num = 0;
    uint64_t sqe_num_last = 0;
    uint64_t total_cpl_num = 0;
    uint64_t total_sq_update_num = 0;
    uint32_t cid_loc_table[MAX_CID];
    cid_state_t sq_state_table[MAX_QUEUE];
    uint8_t cq_seen_table[MAX_QUEUE];     // [改动4] CQ 侧记账表（乱序安全）

    for (int i = 0; i < MAX_CID; i++)
    {
        cid_loc_table[i] = LOC_INVALID;
    }

    for (int i = 0; i < MAX_QUEUE; i++)
    {
        sq_state_table[i] = CID_FREE;
        cq_seen_table[i] = 0;
    }
    int64_t time0 = AscendC::GetSystemCycle();
    AscendC::printf("sq qs = %d, cq qs = %d\n", qp->sq.qs, qp->cq.qs);
    uint64_t max_loop = 10000000;
    uint64_t stat_cid = 0;
    while (total_cpl_num < n_reqs && max_loop > 0)
    {
        max_loop--;
        uint32_t temp_pos = qp->sq.tail & (qp->sq.qs_minus_1);
        __gm__ uint8_t* sq_vaddr_gm = (__gm__ uint8_t*)(qp->sq.vaddr64);
        __gm__ uint8_t* sq_loc_batch = (__gm__ uint8_t*)(((__gm__ nvm_cmd_t*)(sq_vaddr_gm)) + temp_pos);
        for (int k = 0; k < BATCH_SIZE; k++) {
            if (sqe_num >= n_reqs) {
                break;
            }
            AscendC::printf("prp_idx = %d, sqe_num = %d, cid_offset = %d \n", prp_idx, sqe_num, cid_offset);
            cur_prp_idx = prp_idx + sqe_num;

            uint16_t cid = (stat_cid + 1) % MAX_CID;
            if (cid_loc_table[cid] != LOC_INVALID)
            {
#if defined(ENABLE_ASCENDC_DUMP)
                AscendC::printf("cid is in used, cid = %d\n", cid);
#endif
                continue;
            }
            // Check if queue is full
            if (((qp->sq.tail + 1) & (qp->sq.qs_minus_1)) == qp->sq.head)
            {
                AscendC::printf("queue is full \n");
                break;
            }
            uint32_t sq_pos = qp->sq.tail & (qp->sq.qs_minus_1);

            // Check if sq loc is complated
            if (sq_state_table[sq_pos] == CID_SUBMITTED)
            {
#if defined(ENABLE_ASCENDC_DUMP)
                AscendC::printf("sq loc is complated, sq_pos = %d \n", sq_pos);
#endif
                break;
            }
            qp->static_cid++;
            __gm__ uint8_t* sq_loc = sq_enqueue(&qp->sq);
            cid_loc_table[cid] = sq_pos;
            sq_state_table[sq_pos] = CID_SUBMITTED;
            AscendC::printf("submit_cids %d\n", cid);
            uint64_t cmd_lbas = starting_lba + sqe_num * n_blocks;
            uint8_t opcode = (access_type == WRITE) ? NVM_IO_WRITE : NVM_IO_READ;
            nvm_cmd_header(sq_loc, cid, opcode, qp->nvmNamespace);
            if (cur_prp_idx >= pc->n_pages) {
                cur_prp_idx = 0;
            }
            uint64_t prp1 = pc->prp1[cur_prp_idx];
            uint64_t prp2 = 0;
            if (pc->prps)
            {
                prp2 = pc->prp2[cur_prp_idx];
            }

            nvm_cmd_data_ptr(sq_loc, prp1, prp2);
            nvm_cmd_rw_blks(sq_loc, cmd_lbas, n_blocks);
            if (++qp->sq.tail == qp->sq.qs)
            {
                qp->sq.tail = 0;
            }
            sqe_num++;
            stat_cid++;
        }

        if (sqe_num_last != sqe_num)
        {
            if (temp_pos + (sqe_num - sqe_num_last) > (qp->sq.qs_minus_1))
            {
                dcci_cachelines(sq_loc_batch, (qp->sq.qs - temp_pos) * 64);
                dcci_cachelines(sq_vaddr_gm, (sqe_num - sqe_num_last - (qp->sq.qs_minus_1) + temp_pos) * 64);
            }
            else
            {
                dcci_cachelines(sq_loc_batch, (sqe_num - sqe_num_last) * 64);
            }
            ring_sq_db(&qp->sq);
            AscendC::printf("ring_sq_db, sqe_num_last = %d \n", sqe_num_last);
            sqe_num_last = sqe_num;
        }
        uint32_t remain_cnt = BATCH_SIZE;

        uint32_t loc = 0;
        uint32_t cpl_cnt = cq_poll_window(&qp->cq, &qp->sq, cid_loc_table, sq_state_table, cq_seen_table);
        if (cpl_cnt == 0) {
            continue;
        }
        sq_update(&qp->sq, sq_state_table, sqe_num, total_sq_update_num);
        total_cpl_num += cpl_cnt;
    }

    int64_t time4 = AscendC::GetSystemCycle();
#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::printf("finish %d access, 0=READ 1=WRITE\n", access_type);
    AscendC::printf("kernel_cpl_num = %d, max_loop = %d \nkernel time = %d us\n", total_cpl_num, max_loop, (time4 - time0) / ration50);

#endif
}

ACLSHMEM_DEVICE void access_data_batch(__gm__ page_cache_d_t* pc, QueuePair* qp, __gm__ IOVec_d* iovecs, uint32_t n_iov, uint32_t access_type) {

    uint64_t total_reqs = 0;
    uint32_t req_size = pc->page_size;
    uint32_t qp_block_size_log = qp->block_size_log;
    int64_t ration50 = 50.0;
    uint64_t cur_prp_idx = 0;
    uint64_t sqe_num = 0;
    uint64_t sqe_num_last = 0;
    uint64_t total_cpl_num = 0;
    uint64_t total_sq_update_num = 0;
    uint64_t cur_iov = 0;
    uint32_t cid_loc_table[MAX_CID];
    cid_state_t sq_state_table[MAX_QUEUE];
    uint8_t cq_seen_table[MAX_QUEUE];     // [改动4] CQ 侧记账表（乱序安全）
    int64_t time0 = AscendC::GetSystemCycle();

    AscendC::printf("[access_data_batch] ! sq.tail=%d, sq.head=%d, sq.phase=%d, cq.head=%d\n",
                    qp->sq.tail, qp->sq.head, qp->sq.phase, qp->cq.head);
    AscendC::printf(" cq.qs_minus_1=%d, cq.qs_log2=%d\n",
                    qp->cq.qs_minus_1, qp->cq.qs_log2);

    for (int m = 0; m < n_iov; m++)
    {
        uint32_t reqs_num = iovecs[m].length / req_size;
        total_reqs += reqs_num;
    }
    for (int i = 0; i < MAX_CID; i++)
    {
        cid_loc_table[i] = LOC_INVALID;
    }

    for (int i = 0; i < MAX_QUEUE; i++)
    {
        sq_state_table[i] = CID_FREE;
        cq_seen_table[i] = 0;
    }

    int64_t time1 = AscendC::GetSystemCycle();

    uint64_t max_loop = 100000000;
    uint64_t last_success_loop = 100000000;
    // 2026-07-31：stall 调试分支默认关闭（test_time=0）。
    // 原实现 test_time=10 且分支内含 qp->cq.head += qp->cq.qs——人为把 head
    // 跳一整圏会使软件 head 与硬件相位奇偶永久错位（ABA），把一次性卡顿
    // 变成永久 wedge（507035）。需要诊断时再打开，且务必先删掉 +=qs。
    uint64_t test_time = 0;
    uint32_t n_reqs = iovecs[cur_iov].length / req_size;
    uint64_t starting_lba = iovecs[cur_iov].offset >> qp_block_size_log;
    uint64_t prp_idx = iovecs[cur_iov].prp_idx;
    uint64_t n_blocks = req_size >> qp_block_size_log;
    uint64_t stat_cid = 0;

    AscendC::printf("total_cpl_num = %d, total_reqs = %d \n", total_cpl_num, total_reqs);
    int64_t cntSqEnq = 0;
    int64_t cntCqPoll = 0;
    int64_t cntTotalTime = 0;
    int64_t maxAveSqeReqTime = 0;
    while (total_cpl_num < total_reqs && max_loop > 0)
    {
        max_loop--;
        uint32_t temp_pos = qp->sq.tail & (qp->sq.qs_minus_1);
        __gm__ uint8_t* sq_vaddr_gm = (__gm__ uint8_t*)(qp->sq.vaddr64);
        __gm__ uint8_t* sq_loc_batch = (__gm__ uint8_t*)(((__gm__ nvm_cmd_t*)(sq_vaddr_gm)) + temp_pos);
        int64_t time2 = AscendC::GetSystemCycle();
        for (int k = 0; k < BATCH_SIZE; k++) {
            if (sqe_num >= n_reqs) {
                break;
            }
            cur_prp_idx = prp_idx + sqe_num;

            uint16_t cid = qp->sq.head_copy % MAX_CID;
            if (cid_loc_table[cid] != LOC_INVALID)
            {
#if defined(ENABLE_ASCENDC_DUMP)
                AscendC::printf("cid is in used, cid = %d\n", cid);
#endif
                continue;
            }
            // Check if queue is full
            if (((qp->sq.tail + 1) & (qp->sq.qs_minus_1)) == qp->sq.head)
            {
                break;
            }
            uint32_t sq_pos = qp->sq.tail & (qp->sq.qs_minus_1);

            // Check if sq loc is complated
            if (sq_state_table[sq_pos] == CID_SUBMITTED)
            {
#if defined(ENABLE_ASCENDC_DUMP)
                AscendC::printf("sq loc is complated, sq_pos = %d \n", sq_pos);
#endif
                break;
            }
            __gm__ uint8_t* sq_loc = sq_enqueue(&qp->sq);
            cid_loc_table[cid] = sq_pos;
            sq_state_table[sq_pos] = CID_SUBMITTED;
            uint64_t cmd_lbas = starting_lba + sqe_num * n_blocks;
            uint8_t opcode = (access_type == WRITE) ? NVM_IO_WRITE : NVM_IO_READ;
            nvm_cmd_header(sq_loc, cid, opcode, qp->nvmNamespace);
            if (cur_prp_idx >= pc->n_pages) {
                cur_prp_idx = 0;
            }
            uint64_t prp1 = pc->prp1[cur_prp_idx];
            uint64_t prp2 = 0;
            if (pc->prps)
            {
                prp2 = pc->prp2[cur_prp_idx];
            }

            nvm_cmd_data_ptr(sq_loc, prp1, prp2);
            nvm_cmd_rw_blks(sq_loc, cmd_lbas, n_blocks);
            if (++qp->sq.tail == qp->sq.qs)
            {
                qp->sq.tail = 0;
            }
            sqe_num++;
            qp->sq.head_copy++;
        }
        uint64_t current_sqe = sqe_num - sqe_num_last;
        if (sqe_num_last != sqe_num)
        {
            if (temp_pos + (sqe_num - sqe_num_last) > (qp->sq.qs_minus_1))
            {
                dcci_cachelines(sq_loc_batch, (qp->sq.qs - temp_pos) * 64);
                dcci_cachelines(sq_vaddr_gm, (sqe_num - sqe_num_last - (qp->sq.qs_minus_1) + temp_pos) * 64);
            }
            else
            {
                dcci_cachelines(sq_loc_batch, (sqe_num - sqe_num_last) * 64);
            }
            ring_sq_db(&qp->sq);
            sqe_num_last = sqe_num;
        }

        uint32_t remain_cnt = BATCH_SIZE;
        int64_t time3 = AscendC::GetSystemCycle();
        uint32_t loc = 0;

        if ((last_success_loop - max_loop > 50 * qp->sq.qs) && test_time > 0)
        {
            test_time--;
            AscendC::printf("submit_cid_last =  %d\n", qp->sq.head_copy % MAX_CID);

            uint32_t test_cpl = cq_poll_all_printf(&qp->cq, cid_loc_table, sq_state_table, loc);
            AscendC::printf("test_cpl = %d\n", test_cpl);
            // 已删除 qp->cq.head += qp->cq.qs（相位错位地雷，见上方注释）
            uint32_t test_cpl2 = cq_poll_all_printf(&qp->cq, cid_loc_table, sq_state_table, loc);
            AscendC::printf("test_cpl2 = %d\n", test_cpl2);
        }
        uint32_t cpl_cnt = cq_poll_window(&qp->cq, &qp->sq, cid_loc_table, sq_state_table, cq_seen_table);
        if (cpl_cnt != 0) {
            sq_update(&qp->sq, sq_state_table, total_reqs, total_sq_update_num);
            total_cpl_num += cpl_cnt;
            last_success_loop = max_loop;
        }
        int64_t time4 = AscendC::GetSystemCycle();
        if (sqe_num == n_reqs) { // 发完一个外部定义的IO的sqe
            cur_iov++;
            if (cur_iov < n_iov)
            {
                sqe_num = 0;
                sqe_num_last = 0;
                n_reqs = iovecs[cur_iov].length / req_size;
                starting_lba = iovecs[cur_iov].offset >> qp_block_size_log;
                prp_idx = iovecs[cur_iov].prp_idx;
            }
            else {
                cur_iov = n_iov;
            }
        }
        int64_t time5 = AscendC::GetSystemCycle();

        cntSqEnq += time3 - time2;
        cntCqPoll += time4 - time3;
        if (current_sqe != 0 && cntSqEnq / current_sqe > maxAveSqeReqTime)
        {
            maxAveSqeReqTime = cntSqEnq / current_sqe;
        }
    }

    int64_t time6 = AscendC::GetSystemCycle();
    cntTotalTime = time6 - time1;
#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::printf("finish %d access, 0=READ 1=WRITE, sq_depth = %d, cq_depth = %d\n", access_type, qp->sq.qs, qp->cq.qs);
    AscendC::printf("first for iovecs = %d us\n", (time1 - time0) / ration50);
    AscendC::printf("kernel_cpl_num = %d, max_loop = %d \nkernel total time = %d us\n", total_cpl_num, max_loop, (time6 - time1) / ration50);
    AscendC::printf("SqEnqueue time = %d us, CqPoll time = %d us, maxAveSqeReqTime = %d us\n", cntSqEnq / ration50, cntCqPoll / ration50, maxAveSqeReqTime / ration50);
#endif
}

extern "C" __global__ __aicore__
void sequential_access_kernel_test(__gm__ uint8_t* ctrl_in, __gm__ uint8_t* pc_in, uint64_t prp_idx, uint32_t bytes,
                               uint32_t access_type, uint64_t o_offset, __gm__ uint8_t * dump) {
#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::InitDump(false, dump, ALL_DUMPSIZE);
    AscendC::printf("sequential_access_kernel_test inner\n");
#endif

    __gm__ Controller* ctrl = (__gm__ Controller*)ctrl_in;
    __gm__ page_cache_d_t* pc = (__gm__ page_cache_d_t*)pc_in;
    uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
    uint32_t aivId = AscendC::GetBlockIdx();
    uint32_t req_size = pc->page_size;
    uint32_t n_reqs = bytes / req_size;
    uint64_t tid = aivId;
    uint32_t queue = tid % (ctrl->n_qps);
#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::printf("aivNum = %d, aivId = %d\n", aivNum, aivId);
#endif
    int64_t ration50 = 50.0;
    int64_t start = AscendC::GetSystemCycle();

    tid = tid * n_reqs;

    uint64_t start_block = (o_offset + tid * req_size) >> ctrl->d_qps[queue].block_size_log ;
    uint64_t n_blocks = req_size >> ctrl->d_qps[queue].block_size_log;
#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::printf("before read/write_data, tid = %d, start_block = %d, req_size = %d, n_reqs = %d, pc->n_pages = %d, n_blocks = %d, block_size_log = %d\n",
    tid, start_block, req_size, n_reqs, pc->n_pages, n_blocks, ctrl->d_qps[queue].block_size_log);
#endif
    access_data(pc, (ctrl->d_qps)+(queue), start_block, n_blocks, prp_idx, n_reqs, aivNum * n_reqs, access_type);

    int64_t end = AscendC::GetSystemCycle();
}

extern "C" __global__ __aicore__
void batch_access_kernel(__gm__ uint8_t* ctrl_in, __gm__ uint8_t* pc_in, __gm__ uint8_t* iovecs_in, uint32_t n_iov, uint32_t access_type, __gm__ uint8_t* dump) {
#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::InitDump(false, dump, ALL_DUMPSIZE);
    AscendC::printf("batch_access_kernel inner\n");
#endif

    __gm__ Controller* ctrl = (__gm__ Controller*)ctrl_in;
    __gm__ page_cache_d_t* pc = (__gm__ page_cache_d_t*)pc_in;
    __gm__ IOVec_d* iovecs = (__gm__ IOVec_d*)iovecs_in;
    uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
    uint32_t aivId = AscendC::GetBlockIdx();

    uint64_t tid = aivId;
    uint32_t queue = tid % (ctrl->n_qps);
    int64_t ration50 = 50.0;
    int64_t start = AscendC::GetSystemCycle();

    access_data_batch(pc, (ctrl->d_qps)+(queue), iovecs, n_iov, access_type);

    int64_t end = AscendC::GetSystemCycle();
}

void readwrite_demo(uint32_t block_dim, void *stream, uint8_t* ctrl_in, uint8_t* pc_in, uint64_t prp_idx, uint32_t bytes,
                    uint32_t access_type, uint64_t o_offset, uint8_t* dump)
{
#if defined(ENABLE_ASCENDC_DUMP)
    printf("start sequential_access_kernel_test \n");
#endif
    sequential_access_kernel_test<<<block_dim, nullptr, stream>>>(ctrl_in, pc_in, prp_idx, bytes, access_type, o_offset, dump);
}

void readwrite_batch(uint32_t block_dim, void *stream, uint8_t* ctrl_in, uint8_t* pc_in, uint8_t* iovecs_in, uint32_t n_iov, uint32_t access_type, uint8_t* dump)
{
    batch_access_kernel<<<block_dim, nullptr, stream>>>(ctrl_in, pc_in, iovecs_in, n_iov, access_type, dump);
}
