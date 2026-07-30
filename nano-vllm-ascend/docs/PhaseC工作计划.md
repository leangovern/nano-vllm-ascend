# Phase C 工作计划：HiSparse 稀疏取回通路

> 前置：Phase A/B 已收官（prefix cache 块 ⇄ SSD 的下沉/读回在 NDS 真机全绿）。
> Phase C 目标：把"**运行中序列的 KV 整体下沉 SSD、每步按 top-k 批量取回**"
> 这条 HiSparse 核心通路跑通并量化性能。

## 一、范围界定（重要）

完整 HiSparse = 稀疏选择 + 部分 KV 取回 + 稀疏 attention。当前 dense attention
内核要求完整 block_table（不能只读部分块），因此 Phase C 拆成两段：

| 段 | 内容 | 精度验证方式 |
|---|---|---|
| **C-now（本次交付）** | 取回**机械装置与数据面**：selector 可插拔、序列 KV 整体下沉、每步 top-k 批量取回、延迟/吞吐量化 | gather-all 模式（topk≥块数时取回全部）→ 输出与基线逐字一致 |
| C-later（Phase D） | top-k < all 的真实稀疏推理 | 需 V3.2 indexer/稀疏 attention kernel，届时 oracle selector 直接对接 |

## 二、工作包与状态

| # | 内容 | 文件 | 状态 |
|---|---|---|---|
| C1 | `SparseRetriever`：`offload_seq`（序列整块下沉 SSD）+ `gather`（按 selector 批量取回）+ 4 种 selector（all/recency/random/oracle-stub） | `nanovllm/engine/sparse_retriever.py` | ✅ 本次实现 |
| C2 | 验证脚本 S1/S2/S3 | `test_sparse.py` | ✅ 本次实现 |
| C3 | S1 单元：offload→污染→gather→KV 逐字节一致（本地 stub 已预检） | — | ✅ 预检通过，待真机 |
| C4 | S2 端到端：基线 vs（prefill 后下沉 + 每步 gather-all）逐字一致 | — | ⏳ **待你真机** |
| C5 | S3 性能：gather 延迟 vs topk（4/8/16/32/all）→ C-P1 性能报告 | — | ⏳ **待你真机** |
| C6 | 图模式复验 S2（enforce_eager=False） | — | ⏳ S2 通过后 |

## 三、设计要点

1. **不动 attention、不动调度器**：retriever 由测试/上层在 step 边界驱动
   （两次 graph replay 之间），图模式约束天然满足；
2. **取回复用 Phase B 已验证原语**：`offloader.restore`（8KB 细分 batch_read），
   数据面零新代码、零新风险；
3. **oracle selector 预留**：接口为 `select(n_blocks, seq)`，Phase D 接 V3.2
   indexer 输出时只需替换这一个方法；
4. **inplace 模式**：C-now 阶段块保持分配（下沉=复制到 SSD，取回=覆写同值），
   绕开 BM 生命周期复杂性，把验证聚焦在数据面与编排；
5. **swap 模式**（下沉后释放 HBM、取回时重分配并改写 block_table）已在
   Phase A/B 由钩子路径覆盖（淘汰/抢占语义），不再重复验证。

## 四、真机验证命令

```bash
source env_nds.sh；rpc_server 拉起（qd 256）
python3 test_sparse.py s1     # 单元（秒级）
python3 test_sparse.py s2     # 端到端逐字一致（默认 host 后端，无需 NDS）
# 改 test_sparse.py 中 BACKEND = "nds" 后：
python3 test_sparse.py s2     # 真 SSD 通路
python3 test_sparse.py s3     # 性能报告（gather 延迟 vs topk）
```

## 五、风险

| 风险 | 对策 |
|---|---|
| 3584 条 8KB IOVec 的 Python 构造开销 | S3 直接量化；超 1ms 则上 C 侧构造或增大 `_CHUNK`（待库修复） |
| 每步 gather-all 延迟大（29.4MB/块） | S3 报告给出 topk 梯度数据；这正是"MLA 才适合直取"论点的实测支撑 |
