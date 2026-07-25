# SPDX-License-Identifier: Apache-2.0
"""KvOffloader —— nano-vllm-ascend 的 KV block 下沉/读回层（Phase A: host 后端）。

语义：
  - spill(block_id, h, token_ids)：把 HBM 中 block 的全部 KV 拷到 offload tier，
    并登记 hash -> (slot, token_ids) 索引；
  - contains(h, token_ids)：hash + token_ids 双校验查询（防 xxh64 碰撞）；
  - restore(h, dst_block_id)：把 offload tier 中的数据读回 HBM 的目标块。

后端：
  - "host"：host pinned 内存模拟 SSD（Phase A，机制正确性验证，不依赖 NDS）；
  - "nds" ：UMM/NPU2SSD 直驱 SSD（Phase B，本文件内仅占位，签名固定）。

容量满时的淘汰策略：FIFO（最旧 slot 直接覆盖，索引同步删除）。
图模式约束：kv_cache 与本层管理的缓冲均为一次性分配、进程级常驻，
spill/restore 只发生在两次 graph replay 之间（调度阶段），不进图。
"""
from collections import deque

import torch

from nanovllm.utils.logger import init_logger

logger = init_logger(__name__)


class KvOffloader:

    def __init__(self, config):
        self.backend = config.kv_offload_backend
        self.capacity = config.kv_offload_capacity_blocks
        self.index: dict[int, tuple[int, list]] = {}   # hash -> (slot, token_ids)
        self.free_slots: deque[int] = deque(range(self.capacity))
        self.oldest_slots: deque[int] = deque()        # FIFO 淘汰顺序
        self.kv: torch.Tensor | None = None
        self.store: torch.Tensor | None = None
        self.stats = {"spill": 0, "restore": 0, "evict": 0}

        if self.backend == "host":
            pass  # store 在 bind_kv_cache 时按 kv_cache 形状分配
        elif self.backend == "nds":
            # Phase B：初始化 UMM 池（ctypes，参照 demo_e2e_nds.py 的 NdsDataPlane）
            self._init_umm_pool(config.kv_offload_ssd_spec)
        else:
            raise ValueError(f"unknown kv_offload_backend: {self.backend}")

    # ---------- 注入 ----------
    def bind_kv_cache(self, kv_cache: torch.Tensor):
        """kv_cache: (2, L, N, block_size, H*D) 的 NPU 大张量，一次性分配。"""
        self.kv = kv_cache
        # 单块形状 (2, L, block_size, H*D)
        self.block_shape = (kv_cache.shape[0], kv_cache.shape[1]) + tuple(kv_cache.shape[3:])
        if self.backend == "host":
            try:
                self.store = torch.empty((self.capacity,) + self.block_shape,
                                         dtype=kv_cache.dtype, pin_memory=True)
            except RuntimeError:
                # 无 accelerator 的开发机（CI/预检）上 pin_memory 不可用，退化为普通内存
                logger.warning("pin_memory unavailable, falling back to pageable host memory")
                self.store = torch.empty((self.capacity,) + self.block_shape,
                                         dtype=kv_cache.dtype)
            nbytes = self.store.numel() * self.store.element_size()
            logger.info(f"offloader host store: shape={self.store.shape}, "
                        f"{nbytes / 2**30:.2f} GiB, capacity={self.capacity} blocks")
        else:
            # Phase B：整个 kv_cache 一次注册（见 README_NDS.md）
            self._register_kv_cache()

    # ---------- 查询 ----------
    def contains(self, h: int, token_ids: list) -> bool:
        e = self.index.get(h)
        return e is not None and e[1] == list(token_ids)

    # ---------- 下沉 ----------
    def spill(self, block_id: int, h: int, token_ids: list):
        if not self.free_slots:
            victim = self.oldest_slots.popleft()
            for hh, (ss, _) in list(self.index.items()):
                if ss == victim:
                    del self.index[hh]
                    break
            self.free_slots.append(victim)
            self.stats["evict"] += 1
        slot = self.free_slots.popleft()
        if self.backend == "host":
            self.store[slot].copy_(self.kv[:, :, block_id], non_blocking=False)
        else:
            self._umm_write(slot, block_id)
        self.index[h] = (slot, list(token_ids))
        self.oldest_slots.append(slot)
        self.stats["spill"] += 1
        logger.debug(f"offload spill: block {block_id} hash={h:#x} -> slot {slot}")

    # ---------- 读回 ----------
    def restore(self, h: int, dst_block_id: int):
        slot, _ = self.index[h]
        if self.backend == "host":
            self.kv[:, :, dst_block_id].copy_(self.store[slot], non_blocking=False)
            self._sync_device()
        else:
            self._umm_read(slot, dst_block_id)
        self.stats["restore"] += 1
        logger.debug(f"offload restore: slot {slot} hash={h:#x} -> block {dst_block_id}")

    @staticmethod
    def _sync_device():
        # 保守同步：host->device copy 完成后才允许后续 graph replay 读取。
        # 无 NPU 的开发机（T3 单元测试）上跳过。
        if hasattr(torch, "npu"):
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

    # ---------- Phase B 占位（签名固定，host 版不实现） ----------
    def _init_umm_pool(self, spec: str):
        raise NotImplementedError("Phase B: UMM/NDS backend")

    def _register_kv_cache(self):
        raise NotImplementedError("Phase B: UMM/NDS backend")

    def _umm_write(self, slot: int, block_id: int):
        raise NotImplementedError("Phase B: UMM/NDS backend")

    def _umm_read(self, slot: int, block_id: int):
        raise NotImplementedError("Phase B: UMM/NDS backend")
