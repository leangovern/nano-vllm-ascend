# Phase D 工作计划：真实稀疏推理（top-k < all）

日期：2026-07-27 ｜ 前置：Phase A/B/C 全部收官（见 阶段总结ABC.md）

## 0. 目标与定位

Phase C 交付的是"稀疏取回的机械装置"（能下沉、能按块取回、selector 接口齐全），但 gather-all 只是验证形态。Phase D 把它变成**真实 HiSparse 推理**：每步只取回 indexer 选中的 top-k 个块参与 attention，显存占用与取回带宽都降到 k/N，并使取回延迟被预取隐藏。

**目标场景锚定 DeepSeek V3.2**（nano-vllm-ascend-DeepseekV32 仓）：MLA 每 token KV 仅 656B，lightning indexer 每步输出 top-2048 → 每步取回 ≈1.3MB（按当前 390MB/s 约 3.3ms，可预取隐藏）。dense GQA（如 Qwen3）每步 top-k 取回量仍太大，不作为 Phase D 的受益目标，仅作机制回归。

## 1. 核心设计决策

### 1.1 取回参与计算：gather-and-remap（推荐）vs 稀疏 kernel

| 路线 | 做法 | 工作量 | 图兼容 |
|---|---|---|---|
| **A. gather-and-remap（首选）** | 在 HBM 预留固定大小的 **staging 窗口**（top-k 块 × 656B），gather 把选中块取回窗口，**重写 block_table 指向窗口**，现有 dense paged-attention 跑"缩短的上下文" | 小：复用 Phase B/C 全部原语，不动 attention | ✅ 窗口固定 → 形状静态，天然兼容 |
| B. 稀疏 attention kernel | attention 直接消费 top-k 索引，跳过未选块 | 大：需新 kernel/适配 fused_infer_attention | 需额外适配 |

**决策：先 A 后 B（B 视收益决定是否做）**。A 的代价是每步多一次窗口内数据排布（gather 本身就是 DMA 写入窗口，remap 只改 block_table 元数据，零额外拷贝）。关键是 **top-k 固定为 2048**（不足补零块/dummy），保证图模式下所有张量形状恒定——延续"只改内容不改地址/形状"的铁律。

### 1.2 预取管线（隐藏 3.3ms）

- indexer 相邻步 top-k 重叠率高（V3.2 实测 >90%），**t 步的 top-k 集合可直接作为 t+1 步的预取清单**；
- 双缓冲：staging 窗口 ×2，奇偶步交替；预取 DMA 放在**当前步 graph replay 启动之后、下一步调度之前**的空档发起；
- 风险：NDS 库是全同步 IO（`aclrtSynchronizeDevice`）→ 预取线程会阻塞。两种应对：① 独立 Python 线程持独立 acl 上下文做预取（需验证库线程安全性，单 qp 约束下 IO 串行，但可与计算重叠）；② 接受同步，把预取插在两次 replay 之间（占调度间隙，部分隐藏）。先做 ② 保底，再试 ①。

### 1.3 oracle selector 对接

- `SparseRetriever.select("oracle")`：每步从 indexer logits 取 per-seq top-2048 block id 列表（V3.2 indexer 已按 token 粒度打分，块内取 max/均值聚合成块级分数——对齐 V3.2 官方做法）；
- Qwen3 无 indexer → oracle 继续退化 recency，仅用于机制回归。

## 2. 工作包

| 编号 | 内容 | 产出 | 依赖 |
|---|---|---|---|
| D1 | 目标仓调研：nano-vllm-ascend-DeepseekV32 的 MLA/indexer 实现现状、KV cache 几何（块大小、布局）、图模式支持度 | 调研纪要 + 适配差距清单 | — |
| D2 | staging 窗口 + gather-and-remap：KvOffloader 增窗口模式、SparseRetriever.gather 写窗口、block_table remap（含 dummy 补齐定长） | 代码 + 单元测试 | Phase B/C |
| D3 | oracle selector 接 indexer（块级分数聚合、top-2048、与 remap 联动） | 代码 + 单元测试 | D1/D2 |
| D4 | 端到端精度验证：top-2048 vs full attention 输出对比（逐字/困惑度） | D-T2 报告 | D3 |
| D5 | 预取管线（先同步插缝，后试线程化）+ 双缓冲 | 代码 + D-T3 性能报告 | D4 |
| D6 | 性能深挖：coreNum 多核、写路径 64KB 条目验证、库读缺陷修复后 _CHUNK 升级 | 性能报告 | 库方/驱动 |

## 3. 验收标准

| 测试 | 内容 | 通过判据 |
|---|---|---|
| D-T1（单元） | remap 后 attention 读到的块内容 == 原 top-k 块（逐字节/token 级） | 全对 |
| D-T2（精度） | V3.2 长上下文（≥32K token）：top-2048 vs full 输出 | 逐字一致或困惑度差 <0.5%（ indexer 本身有截断误差，以官方稀疏精度为参照） |
| D-T3（性能） | TPOT（取回隐藏率）、HBM KV 占用（全量→窗口）、长上下文 TTFT | 取回延迟隐藏 ≥80%；KV HBM 占用降到 窗口/N |
| 回归 | Phase A/B/C 全部测试（eager + 图模式） | 全绿 |

## 4. 里程碑

- **M1（机制）**：D1+D2 完成，Qwen3 上以 recency-selector 跑通 gather-and-remap 端到端逐字一致（eager + 图模式）——证明 remap 机制正确；
- **M2（真实稀疏）**：D3+D4，V3.2 上 top-2048 精度达标；
- **M3（性能）**：D5+D6，预取隐藏达标，性能报告成文。

## 5. 风险登记

| 风险 | 影响 | 应对 |
|---|---|---|
| V3.2 仓 indexer 未实现/接口不明 | D3 阻塞 | D1 先摸底；最坏情况用注意力分数离线模拟 indexer（精度验证不受影响，性能数字标注口径） |
| NDS 全同步 IO 无法与计算重叠 | 预取隐藏率打折 | 同步插缝保底；推动库方异步化或验证多线程安全 |
| 库 batch 读大条目缺陷不修 | 读带宽停留 390MB/s | coreNum 多核（预期近线性）；每步 1.3MB 场景已够用 |
| 图模式下 block_table 动态重编译 | remap 触发 recompile | 定长窗口 + dummy 补齐，形状恒定；首步即固定 |
| staging 窗口并发多序列 | 窗口容量爆 | 窗口按 max_num_seqs × top-k 预分配；V3.2 656B/token 下 256 序列×2048×656B≈344MB，可接受 |

## 6. 开工入口

D1 调研：克隆/更新 nano-vllm-ascend-DeepseekV32，回答四个问题——① MLA KV cache 张量布局与块大小；② indexer 是否已实现、输出形态；③ attention 走哪个 kernel（fused_infer_attention?）、block_table 如何传入；④ 图模式现状。产出差距清单后进 D2。
