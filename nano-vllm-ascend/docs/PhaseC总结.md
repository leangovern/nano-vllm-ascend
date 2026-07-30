# Phase C 总结：HiSparse 稀疏取回通路（机械装置 + gather-all 验证）

日期：2026-07-27 ｜ 分支：kv-offload-phase-a ｜ 状态：✅ 全部收官（含 C6 图模式复验）

## 1. 范围回顾

- **C-now（本期交付）**：SparseRetriever 稀疏取回机械装置（offload_seq / gather / 4 种 selector 接口），dense attention 下 gather-all 验证机制正确性并量化性能。
- **C-later（Phase D）**：top-k < all 的真实稀疏推理（V3.2 indexer 对接 oracle selector + 稀疏 attention kernel + 跨步预取）。本期 S3 的 topk 梯度表仅为性能标定，正确性只对 all 有保证。

## 2. 交付内容

| 组件 | 说明 |
|---|---|
| `nanovllm/engine/sparse_retriever.py` | offload_seq（整块下沉、hash 链簿记、尾块跳过）、gather（选中块 restore 回 HBM，inplace）、selector（all/recency/random/oracle，oracle 当前退化 recency，预留 V3.2 接口） |
| `test_sparse.py` | S1 单元（offload→污染→gather→逐字节 + selector 形态）、S2 端到端（手动 step：prefill 后下沉，每步 gather-all，与基线逐字对比）、S3 性能（topk 4/8/16/32/all 延迟梯度） |
| NDS 库 `nds_batch_write` | 本期由空实现补齐（见第 4 节） |

## 3. 验收结果

### S1（单元，host）✅
offload/gather 3 块逐字节一致，selector 形态正确，gather=7.77ms。

### S2（端到端逐字一致）✅ host / ✅ nds

| 后端 | 结果 | gather_ms（31 步 × 34 块 = 1054 块） | 块均 |
|---|---|---|---|
| host | 逐字一致（32 tokens） | 1653.6 ms | 1.57 ms |
| nds（真 SSD） | 逐字一致（32 tokens） | 77284.0 ms | 73.3 ms |

### S3（topk 延迟梯度，backend=nds）✅

| topk | 块数 | 均时延(ms) | 块均(ms) |
|---|---|---|---|
| 4 | 4 | 290.90 | 72.73 |
| 8 | 8 | 583.72 | 72.97 |
| 16 | 16 | 1167.66 | 72.98 |
| 32 | 32 | 2337.66 | 73.05 |
| 34(all) | 34 | 2484.42 | 73.07 |

**判读**：块均时延高度平坦（72.7~73.1ms），固定开销可忽略，总时延与块数严格线性——机械装置本身无额外放大，selector 减块即可线性省时，这正是稀疏取回想要的形态。

## 4. 本期关键工程事件：补齐 nds_batch_write

- **问题**：库内 `nds_batch_write` 原为空头实现，UMM 只能以 `UMM_NDS_BATCH_WRITE_EMULATE=1` 逐条 `nds_single_write` 模拟；叠加 8KB chunk 规避（batch 读路径大条目缺陷），一个 28MB 块 = 3584 次单写，每次含 malloc/free + 全设备同步 + stdout 打印，spill 慢至分钟级。
- **修复**（nds_aiv_optimized.cpp）：
  1. 实现 `nds_batch_write`（与 batch_read 同构：prp 翻译 → H2D 拷 IOVec_d → 一次 `readwrite_batch(accessType=1)` → 一次同步）；
  2. d_iovecs/deviceDump 设备缓冲区静态缓存复用；
  3. 每次 IO 的 stdout 计时打印默认关闭（`-DNDS_IO_TIMING` 可开）。
- **效果**：3584×8KB batch 写一次 kernel 完成，`kernel total time = 52.4ms`（28MB ≈ 560MB/s），其中 CqPoll 50.2ms（96%）为介质真实延迟，SqEnqueue 仅 1.3ms。写路径从分钟级降到百毫秒内。
- **注意**：部署后须删除 `UMM_NDS_BATCH_WRITE_EMULATE=1` 并重启 rpc_server（该环境变量由 server 进程读取）。

## 5. 性能现状与优化空间

| 路径 | 现状 | 瓶颈 | 可选优化 |
|---|---|---|---|
| batch write | 28MB / 52ms（≈560MB/s） | CqPoll 等待（介质） | 写路径可试探 64KB 条目（读路径缺陷未波及写，需 test_torch_nds_interleave 写模式验证后调 _umm_write 的 _CHUNK） |
| batch read（gather） | 28MB / 73ms（≈390MB/s） | 单 AIV 核（aivNum=1）顺序提交 3584 条 8KB 请求 | ① nds_init 调大 coreNum（8/16），近似线性提速；② 等库方修 batch 大条目读缺陷后调大 _CHUNK（64KB 条目数减 8 倍） |

当前绝对性能对目标场景（HiSparse MLA：每步 top-2048×656B≈1.3MB）按 390MB/s 约 3.3ms，可被 Phase D 的跨步预取隐藏；dense GQA 每步 gather-all 的开销仅用于机制验证，不是目标形态。

## 5.1 C6 图模式复验 ✅（2026-07-27）

`ENFORCE_EAGER=0 NUM_KV_BLOCKS=300 python3 test_sparse.py s2`：

| 后端 | enforce_eager | 结果 | gather_ms |
|---|---|---|---|
| host | False（max-autotune） | 逐字一致（32 tokens） | 1659.9 |
| nds | False（max-autotune） | **逐字一致（32 tokens）** | 76223.6 |

图模式复验通过，方案核心论证闭环：**所有 DMA（spill/gather）都发生在两次 graph replay 之间的调度阶段，只改 KV cache 内容、不改地址与形状**，图编译对此无感。

复验过程中排掉三个图模式特有的坑（均已修复并固化到测试脚本）：

1. **Scatter tiling 硬约束**：KV cache 写入的 Scatter 算子要求 `num_kvcache_blocks > kvcache_block_size(256)`（`updateOriginShape[0] should be less than dataOriginShape[0]`，scatter_kv_cache.cc:404），eager 模式无此校验。→ 小池淘汰实验（T1 的 65 块）只能在 eager 做；图模式用 `NUM_KV_BLOCKS≥300`。测试已支持 `ENFORCE_EAGER`/`NUM_KV_BLOCKS` env 覆盖。
2. **同进程第二实例 EADDRINUSE**：图模式（max-autotune 后台编译线程持有引用）下前一实例 `exit()` 后 TCPStore 端口释放不及时，第二实例 bind 同端口必挂。→ 第二实例端口 +1（`port_delta`），并支持 `HCCL_PORT` env。
3. 僵尸进程/端口排查纪律同 Phase B（pkill + /proc/net/tcp 检查；`fuser`/`ss` 容器内不可用）。

## 6. 遗留事项

1. ~~C6 图模式复验~~ ✅ 已完成（见 5.1）。
2. Phase D：V3.2 indexer → oracle selector、稀疏 attention kernel、跨步预取管线。
3. 库方跟进：batch 大条目读路径缺陷修复（已提交缺陷报告）；coreNum 多核扩展验证。
4. 真机环境纪律：每次实验前 pkill rpc_server + 删 socket（僵尸连接占单 qp）。

## 7. 提交清单（Phase C 部分）

- `1521263` Phase C: SparseRetriever + test_sparse S1-S3 + PhaseC工作计划
- `5824bc6` fix: test_sparse 适配演进版 Sequence（status==RUNNING）
- `9f31b34` fix: test_sparse 基线组 offloader=None 判空
- `d3a3315` fix: test_sparse 适配 step() 4 元组输出（累计快照）
- 库侧：nds_aiv_optimized.cpp（nds_batch_write 补齐 + 缓冲复用 + 打印降噪）
