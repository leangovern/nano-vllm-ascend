# 阶段总结：UMM KV Offload for nano-vllm-ascend（Phase A → B → C）

日期：2026-07-27 ｜ 分支：kv-offload-phase-a（16 提交）｜ 状态：A/B/C 全部收官

一句话：在 nano-vllm-ascend 上打通了 **KV cache → NDS（NPU Direct Storage）真 SSD** 的卸载/取回闭环，验证了 HiSparse 稀疏取回机械装置的正确性与性能形态，并证明了**图模式（max-autotune）兼容**这一核心卖点。

---

## Phase A：机制闭环（host 假 SSD 后端）

**做了什么**
- 新增 `KvOffloader`（spill/restore/contains 三原语，host pinned 内存充当 SSD）；
- BlockManager 双钩子：钩子A（`_allocate_block` 复用脏块前先 spill）；钩子B（allocate miss 分支查 SSD，命中则分配新块→同步读回→ref_count 对冲归零）；
- 4 个 `kv_offload_*` 配置贯通 config/llm_engine/model_runner；kv_cache 成员化（基地址可计算）；
- 三连修：显式 `num_kvcache_blocks`（小池精确制造淘汰）、sampler 支持 temperature=0 贪心（argmax，逐字对比前提）+ 修上游 `skip_warmup` 失效 bug、LLMEngine.exit 幂等（同进程双实例）。

**验证了什么**
- T1：共享前缀 + 48 条无关长请求挤出 → `spill=22, restore=4`，淘汰/命中计数精确符合预期 → **双钩子时机正确**；
- T2：offload 开关两组输出逐字一致 → **offload 对计算透明**；
- T3：CPU 假 kv_cache spill/restore 逐字节比对 → **数据通路 bit 级无损**。

## Phase B：真数据面（NDS SSD 后端）

**做了什么**
- KvOffloader 增加 nds 后端：ctypes 直连 `libumm.so`（ssd_pool_* 8 函数），建池→add_device→**整个 kv_cache 一次 register_dev_mem**（page_cache.h register_npu_segment 注册 torch 显存）→一次性 ssd_pool_alloc；IOVec 批量读写；
- 环境一键化 `env_nds.sh`；三进程部署形态（rpc_server / umms 可选 / 测试进程）；
- 九大假设排障：库路径、yaml 基线、僵尸 RPC 占单 qp（纪律：实验前重启 rpc_server）、`UMM_NDS_MAX_IO=1MB` 上限、"prefill 后首写必挂"不变量、torch+NDS 交替实验排除并发、py-spy --native 定位 libnds_aiv 内设备同步空转，最终 A/B/C 矩阵实锤 **NDS batch 内核单条 IOVec ≥64KB 读路径缺陷**（已提交库方缺陷报告）；
- 规避：`_CHUNK=8192` IOVec 细分（28MB 块=3584 条）+ DMA 前设备同步护栏 → T1/T2 真 SSD 全绿。

**验证了什么**
- T1/T2 在真 SSD 上复现 host 结果（spill=22/restore=4、逐字一致）→ **UMM ssd_pool 簿记 + NDS 数据面真实可用**；
- 诊断工具沉淀（test_mem_reg.py、test_torch_nds_interleave.py）→ 库缺陷可复现、可二分。

## Phase C：HiSparse 稀疏取回通路（含库侧 batch_write 补齐 + 图模式）

**做了什么**
- `SparseRetriever`：offload_seq（整块下沉 + hash 链簿记 + 尾块跳过）、gather（选中块 restore 回 HBM，inplace）、selector 接口（all/recency/random/oracle，oracle 预留 V3.2 indexer）；
- S1/S2/S3 三测试；连修四个真机 bug（is_prefill 演进、基线 None 判空、step() 4 元组累计快照、图模式 Scatter tiling 约束）；
- **库侧补齐 `nds_batch_write`**（原空头实现 → 与 batch_read 同构，accessType=1；设备缓冲区缓存复用；打印降噪）——spill 从分钟级（3584 次单写模拟）降到一次 kernel 52ms（28MB，≈560MB/s）；
- 图模式适配：`ENFORCE_EAGER`/`NUM_KV_BLOCKS`/`HCCL_PORT` env + 同进程第二实例端口错开。

**验证了什么**
- S1：offload→污染→gather 逐字节一致 + selector 形态 → **机械装置正确**；
- S2：prefill 后下沉、每步 gather-all 与基线逐字一致（host & nds & **图模式**）→ **稀疏取回端到端透明 + 图模式兼容（DMA 全在两次 replay 之间）**；
- S3：topk 4→34 块均时延 72.7~73.1ms **严格线性、零固定开销** → "取多少付多少"形态成立，为 Phase D 真实 top-k 奠定性能预期。

## 关键性能基线（28MB/块，3584×8KB）

| 路径 | 时延 | 带宽 | 瓶颈与优化空间 |
|---|---|---|---|
| batch write（spill） | 52ms/块 | ≈560MB/s | CqPoll 介质等待（96%）；写路径可试 64KB 条目 |
| batch read（gather） | 73ms/块 | ≈390MB/s | 单 AIV 核顺序提交；调大 coreNum 近似线性提速 |
| host memcpy 对照 | 1.57ms/块 | — | 机制验证用 |

对目标场景（HiSparse MLA：每步 top-2048×656B≈1.3MB）折合 ~3.3ms/步，可由 Phase D 跨步预取隐藏。

## 硬约束与纪律（沉淀）

1. NDS 库：batch 读路径单条 IOVec ≥64KB 缺陷（待库方修）→ `_CHUNK=8192`；`UMM_NDS_MAX_IO=1MB`；单 qp/单客户端（实验前 pkill rpc_server + 删 socket）；无 unregister；全同步 IO。
2. 图模式：Scatter tiling 要求 `num_kvcache_blocks > kvcache_block_size(256)` → 小池淘汰实验只能 eager；图模式池子 ≥300。
3. 测试：同进程双 LLM 实例须错开 hccl 端口；异常中断后检查僵尸进程/端口。
