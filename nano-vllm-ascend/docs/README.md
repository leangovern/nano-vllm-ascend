# KV Offload 项目文档索引

本仓为 nano-vllm-ascend 的 KV cache 卸载（HiSparse 场景）工作分支
`kv-offload-phase-a`。文档按用途分四组：

## 一、阶段总结（按时间序）

| 文档 | 内容 |
|---|---|
| [阶段总结ABC.md](阶段总结ABC.md) | Phase A/B/C 里程碑：host 后端机制（T1-T3）、NDS 数据面打通（S1-S4）、图模式兼容（C6 逐字一致） |
| [PhaseB总结与PhaseC规划.md](PhaseB总结与PhaseC规划.md) | Phase B 收口与 C 计划 |
| [PhaseC总结.md](PhaseC总结.md) | Phase C 收口：图模式铁律（replay 间 DMA）、Scatter tiling 约束 |
| [PhaseD工作计划.md](PhaseD工作计划.md) | Phase D：gather-and-remap 稀疏取回、staging 窗口、oracle selector 规划 |

## 二、架构与接口

| 文档 | 内容 |
|---|---|
| [UMM_KV_Offload框架架构与接口文档.md](UMM_KV_Offload框架架构与接口文档.md) | 端到端调用链：vllm → bmpclient → UMM → NDS（L3a/L3b）→ 驱动；面向框架侧同事的接口使用说明 |

## 三、性能基准（E1-E9 全历程）

| 文档 | 内容 |
|---|---|
| [性能基准实验设计.md](性能基准实验设计.md) | E1-E7 实验矩阵设计 |
| [性能基准报告.md](性能基准报告.md) | 主报告：E1-E7 + **附录 A：E8 kernel 流水化修复 / E9 IOVec 向量化**（读 0.375→5.807GB/s 16.6×，写 0.346→4.013GB/s 11.6×，贴盘速 97%） |
| [数据搬运性能报告.md](数据搬运性能报告.md) | E7 纯数据面专项（方法论：bench_io 计时边界、口径定义） |

### 分层优化速查（E8/E9 结论）

| 层 | 优化 | 效果 |
|---|---|---|
| 推理层 | 调度间隙 DMA + gather-and-remap 瞬态机制 | 图模式逐字一致，常驻开销≈0 |
| 适配层 | 多块合一 batch（fd71155）+ IOVec numpy 向量化（31829b4） | host 开销 26ms/块→0.56ms/块 |
| kernel 层 | cq_poll_all 恢复 phase 提前退出 + BATCH_SIZE 16→128 | kernel 12.6×，命令速率 86.4 万 cmd/s（超 73 万满盘标尺） |
| 驱动层 | 无改动 | 盘 6GB/s 能力全程在线 |

安全不变式：`MAX_CID ≥ 2 × queueDepth`（相位 ABA 的 cid 消歧网，
当前 2048 = 2×1024；队列加深须同步放大 cid 空间且表搬 __gm__ 显存）。

## 四、库侧优化源码（tools/nds_kernel/）

| 文件 | 说明 |
|---|---|
| `tools/nds_kernel/read-write_kernel_optimized.cpp` | NDS AIV kernel 流水化修复版（E8）：cq_poll_all 提前 break、BATCH_SIZE=128、MAX_CID/MAX_QUEUE 维持 2048（栈帧限制说明见文件头注释） |
| `tools/nds_kernel/nds_aiv_optimized.cpp` | NDS host 库（L3a）优化版：补齐 nds_batch_write、设备缓冲静态缓存、计时打印宏开关 |

## 五、诊断与基准工具（tools/nds_diag/）

| 工具 | 用法 |
|---|---|
| `bench_io.py` | 纯数据面基准：`python3 tools/nds_diag/bench_io.py [write|read|writeb|readb|all]`（带 b = 多块合一），SIZES/N_BLOCKS/ROUNDS 环境变量可调 |
| `test_mem_reg.py` | 注册/翻译路径验证 |
| `test_torch_nds_interleave.py` | torch 与 NDS 交错正确性 |

端到端基准：`bench_offload.py e2|e3|e4|e5gather|e5remap`（图模式加
`ENFORCE_EAGER=0 NUM_KV_BLOCKS=300`）；正确性：`test_sparse.py s1..s4`。

**NDS 纪律**：每次用例前 `pkill -f umm_nds_rpc_server; rm -f /tmp/nvm_host_rpc.sock`，
重启 rpc_server（单 qp 单客户端，僵尸连接会挂 qp）。
