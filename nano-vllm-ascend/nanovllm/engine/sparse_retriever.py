# SPDX-License-Identifier: Apache-2.0
"""SparseRetriever —— HiSparse 稀疏取回通路（Phase C）。

语义：
  - offload_seq(seq, bm)：把序列的全部整块 KV 下沉到 offload tier（记录
    每块 hash/token_ids），模拟 HiSparse 的 working-set 卸载；
  - gather(seq, bm, idxs)：按 selector 选出的块集合，从 offload tier 批量
    读回序列的 HBM 块（inplace 覆写，block_table 不变）。

selector（可插拔，Phase D 接 V3.2 indexer）：
  - "all"     ：全量取回（正确性验证模式，dense attention 要求完整 KV）
  - "recency" ：最近 topk 块
  - "random"  ：固定种子随机 topk 块（压力测试）
  - "oracle"  ：占位（Phase D 接 indexer 输出，当前退化 recency）

时序约束：所有调用发生在 step 边界（两次 graph replay 之间），
底层 restore 自带 8KB 细分 batch_read + DMA 前同步护栏（Phase B 原语）。
"""
import random
import time
from collections import deque

from nanovllm.utils.logger import init_logger

logger = init_logger(__name__)


class SparseRetriever:

    def __init__(self, offloader, topk_blocks: int = 0, selector: str = "all",
                 window_ids: list[int] | None = None, dummy_id: int = 0):
        assert selector in ("all", "recency", "random", "oracle")
        self.off = offloader
        self.topk = topk_blocks
        self.selector = selector
        # id(seq) -> [(hash, token_ids), ...] 每块索引（offload_seq 时建立）
        self.seq_hashes: dict[int, list] = {}
        # Phase D remap：staging 窗口空闲块 + dummy 块（未选中块的占位）
        self.window_free = deque(window_ids or [])
        self.dummy_id = dummy_id
        self._remap_orig: dict[int, list[int]] = {}       # id(seq) -> 原 block_table
        self._remap_used: dict[int, list[int]] = {}       # id(seq) -> 占用的窗口块
        self.stats = {"offload_seq": 0, "gather": 0, "gather_blocks": 0,
                      "gather_ms": 0.0}

    # ---------- 下沉 ----------
    def offload_seq(self, seq, bm):
        """序列全部整块下沉 SSD（尾块未满不下沉，hash 记 -1 占位）。"""
        hashes = []
        prefix = -1
        todo = []                       # 多块合一下沉：一次同步护栏 + 一次 batch 写
        for i, bid in enumerate(seq.block_table):
            toks = seq.block(i)
            if len(toks) != bm.block_size:
                hashes.append((-1, None))
                continue
            h = bm.compute_hash(toks, prefix)
            prefix = h
            if not self.off.contains(h, toks):
                todo.append((bid, h, list(toks)))
            hashes.append((h, list(toks)))
        if todo:
            self.off.spill_batch(todo)
        self.seq_hashes[id(seq)] = hashes
        self.stats["offload_seq"] += 1
        logger.debug(f"sparse offload_seq: {len(hashes)} blocks "
                     f"({sum(1 for h, _ in hashes if h != -1)} spilled)")

    # ---------- 选择 ----------
    def select(self, n_blocks: int, seq=None) -> list[int]:
        if self.selector == "all" or self.topk <= 0 or self.topk >= n_blocks:
            return list(range(n_blocks))
        if self.selector in ("recency", "oracle"):
            # oracle：Phase D 接 V3.2 indexer；当前退化 recency
            return list(range(n_blocks - self.topk, n_blocks))
        if self.selector == "random":
            rng = random.Random(42)
            idx = list(range(n_blocks))
            rng.shuffle(idx)
            return sorted(idx[: self.topk])
        raise ValueError(self.selector)

    # ---------- 取回 ----------
    def gather(self, seq, bm, block_idx_list: list[int] | None = None):
        """把选中块从 SSD 读回 seq 的 HBM 块（inplace）。返回 (块数, 毫秒)。"""
        hashes = self.seq_hashes.get(id(seq))
        assert hashes is not None, "offload_seq must be called first"
        n = len(seq.block_table)
        idxs = block_idx_list if block_idx_list is not None else self.select(n, seq)
        t0 = time.perf_counter()
        items = [(hashes[i][0], seq.block_table[i]) for i in idxs
                 if hashes[i][0] != -1]
        if items:
            self.off.restore_batch(items)   # 多块合一读：一次同步 + 一次 batch
        cnt = len(items)
        dt = (time.perf_counter() - t0) * 1e3
        self.stats["gather"] += 1
        self.stats["gather_blocks"] += cnt
        self.stats["gather_ms"] += dt
        logger.debug(f"sparse gather: {cnt} blocks in {dt:.2f} ms")
        return cnt, dt

    # ---------- Phase D：gather-and-remap ----------
    def gather_remap(self, seq, block_idx_list: list[int] | None = None):
        """把选中块取回到 staging 窗口，并重写 seq.block_table 指向窗口。

        语义：选中块 → 窗口块（内容来自 SSD）；未选中的整块 → dummy 块占位；
        尾块（h==-1，未下沉）与 decode 新增长的块 → 保留原 HBM 块。
        表长不变（图模式形状恒定）。remap 是每步瞬态：step 前调用本函数，
        step 后必须调 unmap() 还原——否则 seq 结束时 scheduler 会把
        窗口/dummy 块错误释放进空闲池。返回 (块数, 毫秒)。
        """
        hashes = self.seq_hashes.get(id(seq))
        assert hashes is not None, "offload_seq must be called first"
        assert id(seq) not in self._remap_orig, "remap 嵌套：先 unmap"
        n = len(seq.block_table)
        hn = len(hashes)
        idxs = block_idx_list if block_idx_list is not None else self.select(n, seq)
        sel = set(i for i in idxs if i < hn)
        orig = list(seq.block_table)
        new_bt = list(orig)
        used = []
        t0 = time.perf_counter()
        items, slots = [], []
        for i in idxs:
            if i >= hn:
                continue                       # decode 新块：留在原 HBM 块
            h, _ = hashes[i]
            if h == -1:
                continue                       # 尾块：留在原 HBM 块
            assert self.window_free, "staging 窗口耗尽"
            w = self.window_free.popleft()
            items.append((h, w))
            slots.append((i, w))
            used.append(w)
        if items:
            self.off.restore_batch(items)      # 多块合一读：一次同步 + 一次 batch
        for i, w in slots:
            new_bt[i] = w
        cnt = len(items)
        for i in range(min(n, hn)):            # 未选中的整块 → dummy 占位
            if i not in sel and hashes[i][0] != -1:
                new_bt[i] = self.dummy_id
        dt = (time.perf_counter() - t0) * 1e3
        self._remap_orig[id(seq)] = orig
        self._remap_used[id(seq)] = used
        seq.block_table = new_bt
        self.stats["gather"] += 1
        self.stats["gather_blocks"] += cnt
        self.stats["gather_ms"] += dt
        logger.debug(f"sparse gather_remap: {cnt} blocks -> window, {dt:.2f} ms")
        return cnt, dt

    def unmap(self, seq):
        """还原 seq.block_table 并回收窗口块（step 之后必须调用）。"""
        orig = self._remap_orig.pop(id(seq), None)
        if orig is None:
            return
        seq.block_table = orig
        for w in self._remap_used.pop(id(seq), []):
            self.window_free.append(w)
