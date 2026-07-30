# UMM KV Offload 框架架构与接口使用文档

版本：v1.0（2026-07-27）｜ 对应代码：nano-vllm-ascend `kv-offload-phase-a` 分支（Phase A/B/C + Phase D-D2）
读者：推理框架侧同事（vLLM/引擎集成方向）、UMM/NDS 库侧同事、验证同事

---

## 1. 文档目的

本文回答三个问题：

1. **架构**：从推理引擎（vLLM / nano-vllm-ascend）到 bmpclient/UMM，再到底层 NDS 算子与 NVMe 驱动，整个 KV cache 卸载框架分几层、各层职责是什么；
2. **调用链**：一次 KV 块的 spill（下沉）/ restore（取回）/ 稀疏 gather-and-remap，端到端穿过哪些函数、哪些进程、哪些硬件边界；
3. **接口**：我们为框架侧提供了哪些集成接口（Python 引擎层），以及我们消费了库侧的哪些接口（UMM C ABI / NDS），各自的签名、语义、时序约束与纪律。

Phase A/B/C 已在 nano-vllm-ascend 上完成端到端验证（host 内存后端 → NDS 真 SSD → 稀疏取回 → 图模式兼容），Phase D（真实稀疏推理）进行中。所有接口均以"已验证代码"为准描述，非规划口径。

---

## 2. 全景架构

### 2.1 分层视图

```
┌─────────────────────────────────────────────────────────────────┐
│ L0 推理引擎层（框架侧集成面）                                       │
│   vLLM / nano-vllm-ascend                                        │
│   ├─ Scheduler / BlockManager（块分配、淘汰、前缀缓存）             │
│   ├─ ModelRunner（图编译 max-autotune / eager，graph replay）      │
│   └─ Attention kernel（paged attention，按 block_table 读页）      │
├─────────────────────────────────────────────────────────────────┤
│ L1 KV Offload 适配层（本项目交付，引擎内插件）                       │
│   nanovllm/engine/                                               │
│   ├─ kv_offloader.py    KvOffloader：spill/restore/contains       │
│   │                     host 后端（内存模拟）+ nds 后端（真 SSD）    │
│   ├─ block_manager.py   双钩子：复用前 spill / miss 时 restore     │
│   │                     + reserved_tail（Phase D staging 窗口区）  │
│   └─ sparse_retriever.py SparseRetriever：offload_seq / gather /  │
│                           gather_remap+unmap / selector（稀疏取回）│
├─────────────────────────────────────────────────────────────────┤
│ L2 UMM 统一内存管理层（库，libumm.so，C ABI）                      │
│   ssd_pool_*：SSD 池簿记（slot 分配/回收）、设备管理、              │
│   显存注册（register_dev_mem）、批量读写路由                       │
│   ├─ nds 后端 ──→ L3a（数据面）                                   │
│   └─ 其他后端（ndd/文件等，本项目未用）                            │
├─────────────────────────────────────────────────────────────────┤
│ L2' 协调层（可选，多租户场景，本项目验证未启用）                     │
│   umms（中心管理服务）+ bmpclient（RPC 客户端协调库）               │
│   定位：多进程/多租户共享 SSD 池时的配额与协调；                    │
│   单进程独占池时不需要（bmpclient 的 nds tier 按设计返回 UNSUPPORTED）│
├─────────────────────────────────────────────────────────────────┤
│ L3a NDS 数据面（NPU Direct Storage，双进程架构）                   │
│   进程A：业务进程内 libnds_aiv.so（dlopen 由 UMM 完成）            │
│   进程B：umm_nds_rpc_server（独立进程，持有 NVMe 控制器句柄）       │
│   通信：Unix domain socket RPC（UMM_NDS_RPC_SOCKET）               │
├─────────────────────────────────────────────────────────────────┤
│ L3b NPU kernel 层（device 侧）                                     │
│   readwrite_demo（单条 IO）/ readwrite_batch（批量 IOVec）          │
│   AIV 核顺序提交 SQE → 轮询 CQ；page_cache 管理 NPU 显存↔PRP 映射   │
├─────────────────────────────────────────────────────────────────┤
│ L4 驱动与硬件                                                      │
│   libnvm_helper（/dev/libnvm_helper0）→ NVMe SSD                   │
│   NPU 显存（kv_cache）⇄ DMA ⇄ NVMe 控制器 ⇄ SSD NAND              │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 各层一句话职责

| 层 | 职责 | 关键约束 |
|---|---|---|
| L0 引擎 | 决定"哪个块什么时候可以淘汰/需要取回"（调度语义） | 图模式下张量地址/形状恒定 |
| L1 适配层 | 把引擎的块级语义翻译成对 UMM 的 IO 调用；保证**一切 DMA 发生在两次 graph replay 之间** | 只在 step 边界被调用 |
| L2 UMM | SSD 虚拟空间的 slot 簿记（哪个 hash 在哪个 slot）、显存注册、批量 IO 路由到后端 | 单条 IOVec ≤1MB；无 unregister |
| L2' bmpclient/umms | 多租户协调（本项目未启用） | 单进程独占池时旁路 |
| L3a NDS | 把 IOVec 翻译成 NVMe 命令（RPC 到 server 进程执行） | 单 qp、单客户端、全同步 IO |
| L3b kernel | AIV 核提交/完成 NVMe 命令 | batch 单条 ≥64KB 读路径有缺陷（规避：8KB） |
| L4 驱动 | DMA 映射、队列管理 | page_size=8192 |

### 2.3 为什么引擎直连 UMM 而非 bmpclient（分层论证）

- 当前验证形态是**单进程独占 SSD 池**：池的创建、slot 簿记、IO 全在一个进程内闭环，不需要中心协调；
- bmpclient 的价值在**多租户共享**（配额、冲突仲裁、远程池），其 nds tier 按设计直接返回 UNSUPPORTED；
- 结论：引擎 → libumm.so（ssd_pool 簿记 + nds 数据面）是最短正确路径；umms/bmpclient 留作未来多租户工作的接入口，接口边界已在 L2/L2' 之间预留。

---

## 3. 端到端调用链

### 3.1 总时序原则（图模式兼容的生命线）

```
调度阶段（CPU，图外）          执行阶段（NPU，图内）          调度阶段（图外）
────────────────────      ────────────────────────      ──────────────────
spill / restore /              graph replay                spill / restore /
gather_remap（DMA）     →      （只读 kv_cache 内容）   →    unmap（纯元数据）
改 kv_cache【内容】            地址/形状恒定                  改 block_table【值】
```

铁律：**L1 的所有函数只在 step 边界被调用**；它们只改变 kv_cache 的字节内容和 block_table 的整数值，从不改变任何张量的地址与形状。这就是 max-autotune 图编译对 offload 无感的原因（Phase C C6 已验证逐字一致）。

### 3.2 链路一：spill（块淘汰下沉，钩子A）

```
BlockManager._allocate_block(bid)            # 引擎要复用一个脏块
  └─ if block.hash != -1 and offloader:      # 块登记过（整块）
       KvOffloader.spill(bid, hash, token_ids)
         ├─ slot = free_slots.popleft()      # 无空闲 slot → LRU 逐出最老 slot
         ├─ [nds] torch.npu.synchronize()    # 护栏：排空在途 torch kernel
         ├─ [nds] _make_iovs(slot, bid)      # 28MB 块 → 56 段 × 64 条 8KB
         │         = 3584 条 IOVec           # （vaddr=kv_cache 内地址, length=8KB,
         │                                  #   offset=slot 基址 + 段内偏移）
         └─ [nds] ssd_pool_batch_write(pool, iovs, 3584)
                    [UMM] 路由 nds 后端
                    [L3a] RPC → umm_nds_rpc_server
                    [L3b] readwrite_batch(accessType=1)
                          find_segment_by_vaddr → prp_idx（显存→PRP 映射）
                          AIV 提交 3584 条 SQE → CqPoll 等齐
                    [实测] 28MB / 52.4ms ≈ 560MB/s
         └─ index[hash] = (slot, token_ids)  # L1 侧 hash→slot 簿记
       block.reset()                          # 之后引擎覆写该块，安全
```

### 3.3 链路二：restore（前缀缓存 SSD 命中取回，钩子B）

```
BlockManager.allocate(seq)
  └─ 逐块算 hash：HBM miss（hash_to_block_id 无）
       └─ if offloader.contains(hash, token_ids):      # 查 L1 簿记
            ssd_bid = free_block_ids[0]
            _allocate_block(ssd_bid)                    # （可能递归触发 spill）
            KvOffloader.restore(hash, dst_block_id=ssd_bid)
              ├─ slot, _ = index[hash]
              └─ [nds] _umm_read(slot, ssd_bid)         # ssd_pool_batch_read
                        [L3b] readwrite_batch(accessType=0)
                        [实测] 28MB / 73ms ≈ 390MB/s
            blocks[ssd_bid].ref_count = 0               # 对冲：allocate 流程会 +1
            hash_to_block_id[hash] = ssd_bid            # 登记为 HBM 命中
```

### 3.4 链路三：稀疏 gather-and-remap（Phase D，HiSparse 主链路）

```
每步 decode 的 step 边界（调度阶段，图外）：

SparseRetriever.gather_remap(seq)
  ├─ idxs = selector.select(n_blocks)       # all / recency / oracle(→V3.2 indexer)
  ├─ for i in idxs:
  │     w = window_free.popleft()           # staging 窗口块（kv_cache 尾部保留区）
  │     offloader.restore(hash[i], w)       # SSD → 窗口块（同链路二的 IO 路径）
  │     new_bt[i] = w
  ├─ 未选中整块 → new_bt[i] = dummy_id      # 稀疏语义：凑数占位
  ├─ 尾块/新块  → 保留原 HBM 块             # 未下沉的块不受影响
  └─ seq.block_table = new_bt               # 表长不变！只改值（图兼容）

  llm.step()                                 # graph replay，attention 按新表读页

SparseRetriever.unmap(seq)                   # step 后必须立即调用：
  ├─ seq.block_table = 原表                  # 否则 seq 结束时 scheduler 会把
  └─ 窗口块回收                              # 窗口/dummy 块错误释放进空闲池
```

设计动机：稀疏卸载释放 HBM 后，原块已被他人占用，**inplace 取回的前提不存在**；remap 用定长窗口做"集体宿舍"，使取回目的地、表长、attention 输入形状全部恒定，且**不需要新稀疏 attention kernel**。

### 3.5 跨进程视图（nds 后端一次 batch IO）

```
业务进程（python）                RPC server 进程                  硬件
────────────────                  ──────────────────              ──────
KvOffloader._umm_write/read
 → ssd_pool_batch_*(libumm)
   → nds 后端 (libnds_aiv)
     → RPC(Unix socket)   ──→     umm_nds_rpc_server
                                  → readwrite_batch
                                    → AIV kernel 提交 SQE   ──→   NVMe 控制器
                                    → CqPoll 等待完成       ←──   DMA: HBM⇄SSD
     ← 同步返回（全同步 IO）  ←──   完成
```

---

## 4. 部署形态与环境变量

### 4.1 进程拓扑（单进程独占池形态）

| 进程 | 启动 | 职责 |
|---|---|---|
| `umm_nds_rpc_server` | 手动，**先于一切** | 持有 NVMe 控制器，执行真实 IO |
| 推理/测试进程 | 正常启动 | dlopen libnds_aiv，RPC 客户端 |
| `umms` | 不需要 | 单进程独占池时旁路 |

**纪律**（血的教训）：NDS 库单 qp/单客户端，客户端异常退出会留僵尸连接占住 qp，新客户端挂死在 `qp_id=4`。每次实验前：

```bash
pkill -f umm_nds_rpc_server; rm -f /tmp/nvm_host_rpc.sock
source env_nds.sh && umm_nds_rpc_server > rpc_server.log 2>&1 &
# 测试异常中断后还需检查僵尸 python 进程与 hccl 端口（/proc/net/tcp 查 69A8=28000）
```

### 4.2 环境变量（env_nds.sh 口径）

| 变量 | 值/示例 | 作用 |
|---|---|---|
| `LD_LIBRARY_PATH` | `driver_bin/` | libumm/libnds_aiv/libnvm_host 及其传递依赖（aclshmem_bam 等） |
| `UMM_CLIENT_LIB` | `.../libumm.so` | KvOffloader ctypes 加载目标 |
| `UMM_LIBNVM_PATH` | `.../libnvm_host.so` | rpc_server dlopen 用 |
| `UMM_NDS_PATH` / `UMM_NDS_PRELOAD` | 库路径 | UMM nds 后端加载 |
| `UMM_NDS_RPC_SOCKET` | `/tmp/nvm_host_rpc.sock` | RPC 地址 |
| ~~`UMM_NDS_BATCH_WRITE_EMULATE`~~ | **已删除** | batch_write 已补齐真实现，模拟开关必须移除 |

---

## 5. 接口文档

### 5.1 引擎集成接口（L1 → 框架侧同事）

#### 5.1.1 配置项（Config 新增字段）

| 字段 | 类型/默认 | 语义 |
|---|---|---|
| `kv_offload_enable` | bool / False | 总开关 |
| `kv_offload_backend` | str / "host" | `"host"`（内存模拟，验证用）\| `"nds"`（真 SSD） |
| `kv_offload_capacity_blocks` | int / 128 | offload tier 容量（块数），决定 SSD 虚拟空间申请量 |
| `kv_offload_ssd_spec` | str / `"nds:0+0x40000000"` | UMM 设备描述串（透传 ssd_pool_add_device） |
| `kv_sparse_window_blocks` | int / 0 | Phase D staging 窗口块数（kv_cache 尾部保留，0=关闭） |

另：测试侧 env——`ENFORCE_EAGER` / `NUM_KV_BLOCKS` / `HCCL_PORT` / `WINDOW_BLOCKS`。

#### 5.1.2 KvOffloader（`nanovllm/engine/kv_offloader.py`）

```python
class KvOffloader:
    def __init__(self, config)            # 按 config 建后端；nds 时 dlopen libumm
    def bind_kv_cache(self, kv_cache)     # 引擎分配 kv_cache 后调用：
                                          #   记录基址/几何；nds 时建池+注册显存+申请SSD空间
    def contains(self, h, token_ids) -> bool     # 查 hash 是否在 offload tier
    def spill(self, block_id, h, token_ids)      # 块下沉（钩子A调用点）
    def restore(self, h, dst_block_id)           # 取回到指定 HBM 块
    def close(self)                              # 销毁池（进程退出路径）
```

**调用纪律（框架侧必须遵守）**：
1. 全部方法**只能在 step 边界调用**（两次 graph replay 之间）；spill 内部已含 `torch.npu.synchronize()` 护栏；
2. `spill` 必须在引擎覆写该块**之前**完成（`_allocate_block` 内调用天然满足）；
3. `restore` 是同步 IO，返回时数据已在 HBM，可直接参与下一步计算；
4. hash 语义与 BlockManager 一致：`compute_hash(token_ids, prefix_hash)` 链式，仅整块（满 block_size）有 hash。

#### 5.1.3 BlockManager 钩子与窗口（`nanovllm/engine/block_manager.py`）

- **钩子A**（spill）：`_allocate_block` 复用脏块前自动 spill——框架侧无需显式调用；
- **钩子B**（restore）：`allocate` miss 分支自动查 SSD 并读回，ref_count 对冲——无需显式调用；
- **窗口区**：`BlockManager(num_blocks, block_size, reserved_tail=W)` → 尾部 W 块不进空闲池，`bm.window_block_ids` 可取；`bm.num_blocks` 即引擎既有 dummy 块 id（`num_kvcache_blocks-1`），供 remap 占位。

#### 5.1.4 SparseRetriever（`nanovllm/engine/sparse_retriever.py`，HiSparse 稀疏取回）

```python
rt = SparseRetriever(offloader, topk_blocks=0, selector="all",
                     window_ids=bm.window_block_ids, dummy_id=bm.num_blocks)

rt.offload_seq(seq, bm)        # prefill 完成后：整块下沉 + hash 链簿记（尾块跳过）
idxs = rt.select(n_blocks)     # selector: all | recency | random | oracle(→indexer)
rt.gather(seq, bm, idxs)       # 模式一：inplace 取回（验证用，要求原块仍属本序列）
rt.gather_remap(seq, idxs)     # 模式二（生产形态）：取回窗口 + 重写 block_table
rt.unmap(seq)                  # step 后必调：还原表 + 回收窗口（防释放污染）
rt.stats                       # {offload_seq, gather, gather_blocks, gather_ms}
```

**Remap 瞬态纪律**：`gather_remap` 与 `unmap` 必须成对包裹一次 `llm.step()`，禁止嵌套 remap。表长恒定是图兼容前提。

### 5.2 UMM C ABI（L2，本项目 ctypes 消费口径）

```c
// 池生命周期
void* ssd_pool_create(void);
void  ssd_pool_destroy(void* pool);
// 设备与容量
int   ssd_pool_add_device(void* pool, const char* spec, uint64_t capacity_bytes);
// 显存注册（整个 kv_cache 一次注册；库内部建 DMA 映射/page_cache）
int   ssd_pool_register_dev_mem(void* pool, void* dev_vaddr, uint64_t bytes);
// SSD 虚拟空间申请（返回基址 voff，slot 寻址 = voff + slot*block_bytes）
int   ssd_pool_alloc(void* pool, uint64_t bytes, uint64_t* voff_out);
// 批量 IO（IOVec 与库头文件 ABI 一致）
typedef struct { uint64_t vaddr; uint64_t length; uint64_t offset; } IOVec;
int   ssd_pool_batch_write(void* pool, IOVec* iovs, size_t n_iov);
int   ssd_pool_batch_read (void* pool, IOVec* iovs, size_t n_iov);
```

约定：所有函数返回 0 为成功；IOVec.vaddr 必须在已注册显存范围内；单条 length ≤ `UMM_NDS_MAX_IO`（1MB，超限 rc=-1）；当前安全粒度 8KB（见 §6 库缺陷）。

### 5.3 NDS 接口（L3a，库侧参考）

`nds_init / nds_register / nds_single_read/write / nds_batch_read/write(IOVec*, n)`。本项目补齐了 `nds_batch_write`（原空头实现）：与 batch_read 同构，`readwrite_batch(accessType=1)`，设备缓冲区缓存复用。accessType：读 0 写 1。

---

## 6. 硬约束与已知缺陷（对接必读）

| # | 约束/缺陷 | 影响 | 现状/规避 |
|---|---|---|---|
| 1 | NDS batch 内核单条 IOVec **≥64KB 读路径缺陷**（挂死/vector core exception） | gather 必须细分 | `_CHUNK=8192` 规避（3584 条/块）；缺陷报告已交库方，修复后可调大 |
| 2 | `UMM_NDS_MAX_IO=1MB` | 单条超限 rc=-1（曾致 4MB 静默失败读全零） | 8KB 细分天然满足 |
| 3 | 单 qp / 单客户端，无 unregister | 僵尸连接占 qp | 实验纪律：重启 rpc_server + 删 socket |
| 4 | 全同步 IO（库内 aclrtSynchronizeDevice） | 预取无法与计算重叠 | Phase D 先"插缝预取"，多线程/异步化待库侧 |
| 5 | 图模式 Scatter tiling：`num_kvcache_blocks > kvcache_block_size(256)` | 小池实验只能 eager | 图模式池 ≥300 块 |
| 6 | spill/restore 必须发生在 step 边界 | 违反即破坏图假设 | L1 设计已内建；框架侧集成时保持 |
| 7 | 同进程多引擎实例须错开 hccl 端口 | EADDRINUSE | 测试脚本 `port_delta` 已处理 |

---

## 7. 性能基线（Qwen3-0.6B，28MB/块=3584×8KB，2026-07-27 实测）

| 指标 | 数值 | 备注 |
|---|---|---|
| batch write（spill） | 52.4ms/块 ≈ 560MB/s | CqPoll 占 96%（介质真实延迟） |
| batch read（gather） | 73ms/块 ≈ 390MB/s | 单 AIV 核顺序提交为瓶颈 |
| S3 topk 梯度 | 72.7~73.1ms/块，严格线性 | 零固定开销，"取多少付多少" |
| 目标场景折算 | MLA 每步 top-2048×656B≈1.3MB → ~3.3ms | Phase D 预取隐藏 |
| host memcpy 对照 | 1.57ms/块 | 机制验证基准 |

提速抓手：AIV 多核（coreNum，预期近线性）；写路径 64KB 条目（写未受影响，待验证）；库读缺陷修复后 _CHUNK 升级。

---

## 8. 框架侧对接 Checklist（建议逐条对齐）

1. **集成点确认**：贵框架的块分配/淘汰路径上，等价于 `_allocate_block`（复用前）与 `allocate miss`（SSD 命中）的两个位置在哪里？
2. **时序确认**：offload 调用是否全部落在 step/调度边界？是否存在图内（capture/replay 中）触发路径？（有则必须改造）
3. **kv_cache 形态**：布局（K/V 维度顺序、块维度位置）、基址是否稳定、能否整体注册（需 4096 对齐的段）？
4. **hash 语义**：前缀缓存 hash 算法是否可复用为 SSD 簿记键？（本项目用 xxhash 链式）
5. **窗口与 dummy**：池尾保留窗口 + 1 个 dummy 块的机制能否落入贵框架的 BlockManager？
6. **多实例/多进程**：hccl 端口、RPC socket、设备独占的处理策略。
7. **错误处理**：IO rc≠0、contains 假命中（hash 冲突）的兜底路径（本项目 restore 后依赖 token_ids 二次校验）。
8. **回归基线**：以 greedy（temperature=0）逐字一致作为正确性金标准；性能以块均时延线性度为健康指标。

---

## 9. 附录

- 验证矩阵与原始数据：`docs/阶段总结ABC.md`、`docs/PhaseB总结与PhaseC规划.md`、`docs/PhaseC总结.md`
- 测试入口：`test_offload.py`（T1/T2/T3）、`test_sparse.py`（S1~S4）
- 诊断工具：`tools/nds_diag/test_mem_reg.py`（注册+IO 自检）、`tools/nds_diag/test_torch_nds_interleave.py`（torch/NDS 并发与条目矩阵）
- 排障方法论：py-spy `--native` 定位库内 wedge；A/B/C 条目矩阵二分内核缺陷
- 库缺陷报告：NDS batch 大条目读路径（含复现脚本指引，状态：已提交库方）
