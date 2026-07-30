# UMM KV Offload：Phase A/B 总结 与 Phase C 规划

> 里程碑：nano-vllm-ascend 的 prefix cache 块可经 **NPU 直驱 DMA** 下沉到
> NVMe SSD 并精确读回，端到端生成结果与基线逐字一致。
> 日期：2026-07-25　验证环境：800I A2 + Qwen3-0.6B + NDS 库 + UMM。

---

## 一、验收结果（最终态）

| 测试 | 后端 | 结果 |
|---|---|---|
| T3 单元级（spill/restore 逐字节） | host / nds | ✅ |
| T1 机制（淘汰下沉 + 命中读回计数） | host / **nds** | ✅ `spill=22, restore=4`（=前缀整块数，命中语义精确） |
| T2 正确性（offload 开关两组输出逐字一致） | host / **nds** | ✅ 32 tokens 全同 |

## 二、交付代码（kv-offload-phase-a 分支，7 个提交）

| 提交 | 内容 |
|---|---|
| Phase A 主体 | `kv_offloader.py`（新增）、block_manager 两钩子（`_allocate_block` 复用前 spill、`allocate` miss 分支 SSD 读回）、config 4 项、llm_engine 注入、model_runner kv_cache 成员化、`test_offload.py` |
| fix1 | 显式 `num_kvcache_blocks` 支持（精确制造淘汰压力） |
| fix2 | sampler 支持 `temperature=0` 贪心（argmax）；修上游 `skip_warmup` 失效（`getattr(dict)` bug） |
| fix3 | 同进程双 LLM 实例 `init_process_group` 冲突修复（显式 exit + exit 幂等） |
| Phase B | 四个 `_umm_*` 实装：ctypes 调 `libumm.so` 的 `ssd_pool_*`；整个 kv_cache 一次 `register_dev_mem`；一次性 `ssd_pool_alloc`；IOVec batch 读写 |
| Phase B fix1 | **IOVec 条目细分至 8KB**（规避库 batch 内核大条目缺陷）+ DMA 前 `torch.npu.synchronize()` 护栏 |
| 本文档 + tools/nds_diag | 诊断脚本与文档入库 |

部署形态（单进程独占 SSD 池，两进程即可）：
`umm_nds_rpc_server --ctrl /dev/libnvm_helper0 --ns 1 --qd 256 --socket /tmp/nvm_host_rpc.sock`
+ 推理进程（env 见 `env_nds.sh`：`UMM_CLIENT_LIB/UMM_LIBNVM_PATH/UMM_NDS_PATH/UMM_NDS_PRELOAD/UMM_NDS_RPC_SOCKET/UMM_NDS_BATCH_WRITE_EMULATE=1`，
`LD_LIBRARY_PATH` 含驱动库目录）。umms 簿记服务在多进程共享池时才需要。

## 三、Phase B 真机排障全记录（方法论沉淀）

按排除顺序，每个假设都配了最小实验：

| # | 假设 | 判决实验 | 结论 |
|---|---|---|---|
| 1 | torch_npu 显存不能注册/不能 DMA | `test_mem_reg.py torch`（注册+1MB 写读校验） | ❌ 排除：torch 显存可注册可 DMA |
| 2 | kv_cache 基址未页对齐导致静默跳过注册 | 查 `[PageCache] 注册成功` 日志 + `data_ptr()%4096` | ❌ 排除：注册一次成功（注意库 page_size=8192） |
| 3 | 多段独立注册寻址有坑 | `test_mem_reg.py twobuf` | ❌ 排除 |
| 4 | 单次 IO 超 `UMM_NDS_MAX_IO`（1MB） | 4MB→1MB 对比 | ✅ **命中**（旧脚本失败根因；后端"拒绝不拆分"已验证） |
| 5 | 僵尸 RPC 连接占单 qp（`qp_id=4` 挂死） | 重启 rpc_server 清场 | ✅ **命中**（两次挂死均为此；纪律：每次实验前重启 rpc_server） |
| 6 | SQ 深度不足（64 sqe 打满循环 6 次挂） | rpc_server `--qd 256` | ❌ 排除（挂点不前移） |
| 7 | torch 计算 kernel 与 DMA 并发冲突 | `test_torch_nds_interleave.py`（matmul×10 异步 + IO） | ❌ 排除（无护栏也 5 轮全过） |
| 8 | 大区域（1.9GB）高位页寻址 | 64MB vs 2GB 对比（A/B 组） | ❌ 排除（64MB 同样复现） |
| 9 | **batch 内核大条目缺陷** | 56×512KB vs 448×64KB vs 3584×8KB | ✅ **实锤**：单条 ≥64KB 时 batch_read 挂死 / vector core exception（MTE 总线错误）；8KB 稳定（demo X1 同构） |

**调试方法学**：py-spy（Python 栈）+ `py-spy --native`（C 栈定位 `aclrtSynchronizeDevice` 空转）
+ 逐变量最小复现脚本（每个假设 1 分钟可判）。复现脚本已入库 `tools/nds_diag/`。

## 四、给 NDS 库方的缺陷报告（可直接转发）

**标题**：`nds_batch_read/write` 在大条目 IOVec（单条 ≥64KB）下读路径缺陷

- **现象 A**（56 条×512KB，2GB 注册区）：`batch_read` 提交后内核 wedge，
  库内 `aclrtSynchronizeDevice` 永久空转；写路径 rc=0（未校验落盘正确性）。
- **现象 B**（同形态，64MB 注册区）：读"完成"但设备 vector core exception
  （core 42，`D-cache↔UB 总线非零响应`，MTE 错误，错误码 507035）。
- **对照**：单发 1MB pread/pwrite ✅；batch 3584 条×8KB ✅（5 轮×28MB 与
  torch 计算 kernel 交替全过）；448 条×64KB ❌ 挂死。
- **复现**：`tools/nds_diag/test_torch_nds_interleave.py`（`ARENA_MB=64` 即可）。
- **已知限制（历史确认）**：batch_write 未实现（需 `UMM_NDS_BATCH_WRITE_EMULATE=1`）、
  无 unregister、单 qp/单客户端、全同步 IO。

## 五、当前架构与已知代价

```
nano-vllm 进程（唯一 NDS 客户端）
  BlockManager 钩子 → KvOffloader
    → libumm.so（ssd_pool 簿记 + nds 后端）
      → libnds_aiv.so（8KB×3584 IOVec batch）→ NVMe SSD
umm_nds_rpc_server（控制面，admin queue RPC）
```

- 单块（Qwen3-0.6B）= 29.4MB = 3584 条 8KB IOVec； spill/restore 均为同步调用；
- 8KB 细分是规避性配置（`_CHUNK = 8192`，库修复后可调大）；
- 此版本引擎 prefill 全量重算（命中不省算力）——正确性已闭环，时延收益需
  补"cached 前缀跳过 prefill"（Phase C 顺带做）。

## 六、Phase C 规划：HiSparse 稀疏取回通路

**目标**：把"每步 decode 按 top-k 从 SSD gather KV 块"这条 HiSparse 核心通路
在图模式下跑通并量化性能。

### 背景结论（来自前期分析）

- MLA 压缩 KV（V3.2，656B/token）：每步 top-2048 取回 ≈ 1.3MB，0.4ms——可行；
  dense GQA 不可行于关键路径 → 性能叙事以 MLA 为准，dense 仅验证机制。
- 图模式三约束：形状静态（topk 固定+padding）、地址静态（staging arena 集中
  取回而非读回原块）、任务静态（DMA 在两次 replay 之间，同步点已验证可行）。

### 工作包

| # | 内容 | 复用/新增 | 验收 |
|---|---|---|---|
| C1 | `SparseStagingArena`：固定大小/地址的取回暂存区（如 32 槽×块），一次注册，维护槽位→block_table 映射 | 新增 ~150 行（注册/IO 复用 Phase B 层） | C-T1 机制单测 |
| C2 | 每步 gather 编排：模拟 selector（recency/random/**oracle 注意力权重**）→ 块集合 → batch_read → arena → 重填静态 block_table | 新增 ~100 行 | C-T2 oracle 下开关卸载输出逐字一致（eager） |
| C3 | 图模式适配：gather 前置钩子 + `torch.npu.synchronize` 顺序保证（已验证）+ 静态形状 padding | 改动 ~30 行 | C-T3 图模式下逐字一致 |
| C4 | 性能基线：每步 gather 延迟、batch_read 吞吐（MLA 尺寸模拟 IOVec） | 测量脚本 | C-P1 性能报告 |
| C5 | （延伸）cached 前缀跳过 prefill | 参考上游 CUDA 版 | prefill 命中提速可测 |

### 风险与对策

| 风险 | 对策 |
|---|---|
| 8KB×N 的 batch 读延迟高于预期（细分开销） | C4 先量化；库方修复大条目缺陷后调大 `_CHUNK`；必要时按层合并段 |
| 同步 gather 暴露 decode 关键路径 | Phase D 做跨步投机预取（注意力局部性）；异步 IO 依赖库方演进（已提需求） |
| fused attention 与 DMA 共存（本轮曾怀疑） | 已被交替实验排除；图模式 replay 前同步护栏兜底 |

### Phase C 完成标准

图模式下、oracle selector、KV 卸载开启：decode 每步从 SSD gather top-k 块，
生成结果与基线逐字一致；给出每步 gather 延迟/吞吐的实测报告。
