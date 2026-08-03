from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence
from nanovllm.utils.logger import init_logger

logger = init_logger(__name__)


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int, non_cache_token_ids: list[int] | None = None,
                 reserved_tail: int = 0):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        # Phase D：kv_cache 尾部保留 reserved_tail 个块作为稀疏取回 staging 窗口，
        # 不进入空闲池（块 id 仍可在 kv_cache 中寻址，供 remap 写入）
        assert 0 <= reserved_tail < num_blocks
        self.window_block_ids: list[int] = list(range(num_blocks - reserved_tail, num_blocks))
        self.free_block_ids: deque[int] = deque(range(num_blocks - reserved_tail))
        self.used_block_ids: set[int] = set()
        # Tokens in this set should never trigger cache hits because their
        # embeddings depend on per-request image features.
        self.non_cache_token_ids: set[int] = set(non_cache_token_ids or [])
        # UMM KV offload：由外部注入（llm_engine），None 表示关闭
        self.offloader = None
        self._pending_spill: list = []   # defer_spill 收集槽（flush_spill 冲刷）

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int, defer_spill: bool = False) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # ★ UMM offload 钩子A（spill）：块内容即将被覆写，若有有效 hash
        # （整块且登记过），先下沉到 offload tier。
        # 时序：本函数在 schedule 阶段执行，KV 覆写在随后的 run 阶段，先 spill
        # 后覆写顺序天然正确；且全部发生在两次 graph replay 之间（图外）。
        # defer_spill=True 时只收集到 _pending_spill，由调用方在批量末尾
        # flush_spill() 一次 spill_batch——逐块 spill 每块一次 synchronize
        # 护栏 + 单块调用（~22ms/块，E4 实测 qB 26 块 ≈ 590ms 隐性开销），
        # 合一后摊薄到 ~5ms/块。hash/token_ids 必须在 reset 前捕获。
        if block.hash != -1 and self.offloader is not None:
            if defer_spill:
                self._pending_spill.append((block_id, block.hash, block.token_ids))
            else:
                self.offloader.spill(block_id, block.hash, block.token_ids)
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def flush_spill(self):
        """批量 spill 冲刷：allocate 末尾调用一次（其余单块路径无需）。"""
        if getattr(self, "_pending_spill", None):
            pending, self._pending_spill = self._pending_spill, []
            self.offloader.spill_batch(pending)

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        assert not seq.block_table
        h = -1
        cache_miss = False
        # restore 合一：循环内只收集 (h, dst)，循环末一次 restore_batch。
        # 原逐块 restore 每块一次 synchronize 护栏 + 单块 batch 调用
        # （~39ms/块，E4 实测），合一后摊薄到 ~5ms/块（readb 口径）。
        # 时序等价：读回数据到 run 阶段才被消费，全部发生在调度阶段（图外）。
        restore_pairs: list = []
        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            # adapter vl
            if any(token in self.non_cache_token_ids for token in token_ids):
                cache_miss = True
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1)
            hbm_hit = block_id != -1 and self.blocks[block_id].token_ids == token_ids
            # ★ UMM offload 钩子B（restore）：HBM miss 但 offload tier hit →
            # 分配新块并从 offload tier 同步读回（读回发生在调度阶段，图外）。
            if not hbm_hit and h != -1 and self.offloader is not None \
                    and self.offloader.contains(h, token_ids):
                ssd_bid = self.free_block_ids[0]
                self._allocate_block(ssd_bid, defer_spill=True)
                restore_pairs.append((h, ssd_bid))   # 延迟到循环末合一读回
                # _allocate_block 已将 ref_count 置 1 并移入 used；下方命中分支
                # 会再 ref_count += 1，先对冲归零使最终 ref_count == 1
                self.blocks[ssd_bid].ref_count = 0
                block_id = ssd_bid
                hbm_hit = True
                logger.debug(f"offload restore hit: hash={h:#x} -> block {ssd_bid}")
            if not hbm_hit:
                cache_miss = True
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id, defer_spill=True)
            else:
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    block = self._allocate_block(block_id, defer_spill=True)
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)
        self.flush_spill()   # 先合一 spill（写），再合一 restore（读）
        if restore_pairs:
            self.offloader.restore_batch(restore_pairs)   # 一次护栏 + 一次 batch 读

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        # seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        if len(seq) % self.block_size == 1:
            assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks - 1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            assert last_block.hash == -1
