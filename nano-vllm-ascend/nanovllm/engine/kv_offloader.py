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
import ctypes
import os
from collections import deque

import numpy as np
import torch

from nanovllm.utils.logger import init_logger

logger = init_logger(__name__)


class _UmmNdsIOVec(ctypes.Structure):
    """与 umm/src/transport/ssd_backend_nds.h 的 UmmNdsIOVec 布局一致。"""
    _fields_ = [
        ("vaddr", ctypes.c_void_p),    # NPU device 虚拟地址
        ("length", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),   # 池虚拟偏移
    ]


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
    def _alloc_slot(self, h: int, token_ids: list) -> int:
        """分配一个 slot（必要时 LRU 逐出最老 slot），并登记簿记。"""
        if not self.free_slots:
            victim = self.oldest_slots.popleft()
            for hh, (ss, _) in list(self.index.items()):
                if ss == victim:
                    del self.index[hh]
                    break
            self.free_slots.append(victim)
            self.stats["evict"] += 1
        slot = self.free_slots.popleft()
        self.index[h] = (slot, list(token_ids))
        self.oldest_slots.append(slot)
        return slot

    def spill(self, block_id: int, h: int, token_ids: list):
        slot = self._alloc_slot(h, token_ids)
        if self.backend == "host":
            self.store[slot].copy_(self.kv[:, :, block_id], non_blocking=False)
        else:
            self._umm_write(slot, block_id)
        self.stats["spill"] += 1
        logger.debug(f"offload spill: block {block_id} hash={h:#x} -> slot {slot}")

    def spill_batch(self, items: list):
        """多块合一下沉：items = [(block_id, h, token_ids), ...]。
        nds：一次同步护栏 + 一次 batch 调用（N×3584 条），摊薄 host 固定开销
        （~22~26ms/块 → ~26ms/次）并保持队列饱和。"""
        if not items:
            return
        pairs = [(self._alloc_slot(h, toks), bid) for bid, h, toks in items]
        if self.backend == "host":
            for slot, bid in pairs:
                self.store[slot].copy_(self.kv[:, :, bid], non_blocking=False)
            self._sync_device()
        else:
            self._umm_write_blocks(pairs)
        self.stats["spill"] += len(items)
        logger.debug(f"offload spill_batch: {len(items)} blocks")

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

    def restore_batch(self, items: list):
        """多块合一取回：items = [(h, dst_block_id), ...]（nds 一次 batch 读）。"""
        if not items:
            return
        pairs = [(self.index[h][0], dst) for h, dst in items]
        if self.backend == "host":
            for slot, dst in pairs:
                self.kv[:, :, dst].copy_(self.store[slot], non_blocking=False)
            self._sync_device()
        else:
            self._umm_read_blocks(pairs)
        self.stats["restore"] += len(items)
        logger.debug(f"offload restore_batch: {len(items)} blocks")

    @staticmethod
    def _sync_device():
        # 保守同步：host->device copy 完成后才允许后续 graph replay 读取。
        # 无 NPU 的开发机（T3 单元测试）上跳过。
        if hasattr(torch, "npu"):
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

    # ================================================================
    # Phase B：UMM/NDS 真数据面（ctypes 直调 ssd_pool_*，与
    # demo_e2e_nds.py 的 NdsDataPlane 同一份已验证签名）
    #
    # 磁盘布局：向池一次性申请 capacity * block_bytes 的连续虚拟空间，
    # slot s 占 [base + s*block_bytes, +block_bytes)；块内 2*L 段顺序平铺。
    # 显存布局：kv_cache 形状 (2, L, N, S, HD) 连续行主序，
    # 段 j（kv_idx*L+i）在块 b 的地址 = data_ptr + (j*N + b)*seg_bytes。
    # ================================================================

    def _init_umm_pool(self, spec: str):
        """加载 libumm_client.so 并固定函数签名；池创建推迟到
        _register_kv_cache（那时才知道 block_bytes → 容量）。"""
        self._ssd_spec = spec
        lib_path = os.environ.get("UMM_CLIENT_LIB", "libumm_client.so")
        c = ctypes
        L = self._umm = c.CDLL(lib_path)
        L.ssd_pool_create.restype = c.c_void_p
        L.ssd_pool_create.argtypes = []
        L.ssd_pool_destroy.restype = None
        L.ssd_pool_destroy.argtypes = [c.c_void_p]
        L.ssd_pool_add_device.restype = c.c_int
        L.ssd_pool_add_device.argtypes = [c.c_void_p, c.c_char_p, c.c_uint64]
        L.ssd_pool_alloc.restype = c.c_int
        L.ssd_pool_alloc.argtypes = [c.c_void_p, c.c_uint64,
                                     c.POINTER(c.c_uint64)]
        L.ssd_pool_register_dev_mem.restype = c.c_int
        L.ssd_pool_register_dev_mem.argtypes = [c.c_void_p, c.c_void_p,
                                                c.c_uint64]
        L.ssd_pool_batch_read.restype = c.c_int
        L.ssd_pool_batch_read.argtypes = [
            c.c_void_p, c.POINTER(_UmmNdsIOVec), c.c_size_t]
        L.ssd_pool_batch_write.restype = c.c_int
        L.ssd_pool_batch_write.argtypes = [
            c.c_void_p, c.POINTER(_UmmNdsIOVec), c.c_size_t]
        self._umm_pool = None
        logger.info(f"UMM client lib loaded: {lib_path}, spec={spec}")

    def _register_kv_cache(self):
        """建池、加设备、注册整个 kv_cache、一次性申请 SSD 虚拟空间。"""
        L = self._umm
        seg_bytes = 1
        for d in self.block_shape[2:]:          # (S, HD)
            seg_bytes *= d
        seg_bytes *= self.kv.element_size()
        assert seg_bytes % 4096 == 0, f"段字节数 {seg_bytes} 未 4096 对齐"
        self._seg_bytes = seg_bytes
        self._n_segs = self.block_shape[0] * self.block_shape[1]   # 2 * L
        self._block_bytes = self._n_segs * seg_bytes
        self._kv_base = self.kv.data_ptr()
        self._n_blocks = self.kv.shape[2]

        capacity = self.capacity * self._block_bytes
        self._umm_pool = L.ssd_pool_create()
        assert self._umm_pool, "ssd_pool_create 失败"
        rc = L.ssd_pool_add_device(self._umm_pool, self._ssd_spec.encode(),
                                   capacity)
        if rc != 0:
            raise RuntimeError(
                f"ssd_pool_add_device({self._ssd_spec}) rc={rc} "
                f"（检查 UMM_NDS_PATH/UMM_NDS_PRELOAD/UMM_NDS_RPC_SOCKET 与三进程部署）")
        kv_bytes = self.kv.numel() * self.kv.element_size()
        rc = L.ssd_pool_register_dev_mem(self._umm_pool,
                                         ctypes.c_void_p(self._kv_base),
                                         kv_bytes)
        assert rc == 0, f"ssd_pool_register_dev_mem rc={rc}"
        voff = ctypes.c_uint64(0)
        rc = L.ssd_pool_alloc(self._umm_pool, capacity, ctypes.byref(voff))
        assert rc == 0, f"ssd_pool_alloc({capacity}) rc={rc}"
        self._ssd_base = voff.value
        logger.info(f"UMM pool ready: {self._n_blocks} HBM blocks registered "
                    f"({kv_bytes / 2**30:.2f} GiB), SSD tier "
                    f"{self.capacity} blocks ({capacity / 2**30:.2f} GiB) "
                    f"base_voff={self._ssd_base:#x}, "
                    f"block={self._block_bytes / 2**20:.1f} MiB "
                    f"({self._n_segs} segs x {seg_bytes // 1024} KiB)")

    # batch IOVec 单条上限（字节）：NDS batch 内核安全粒度 8KB（demo X1 验证值；
    # 真机实测单条 ≥64KB 时 batch_read 挂死/vector core exception）
    _CHUNK = 8192

    # IOVec 结构化 numpy dtype（与 _UmmNdsIOVec 24B 布局一致，无填充）
    _IOV_DT = np.dtype([("vaddr", "<u8"), ("length", "<u8"), ("offset", "<u8")])

    def _iov_templates(self):
        """IOVec 模板增量（惰性构建一次）：
        _iov_dv[j,k] = j*N*seg + k*chunk   （vaddr 相对 kv_base + block*seg 的增量）
        _iov_do[j,k] = j*seg   + k*chunk   （offset 相对 ssd_base + slot*block_bytes 的增量）
        段序：kv_idx 主序、层次序、段内 chunk 升序（与原三重循环一致）。"""
        if getattr(self, "_iov_dv", None) is None:
            seg, N, chunk = self._seg_bytes, self._n_blocks, self._CHUNK
            n_chunk = seg // chunk
            jj = np.repeat(np.arange(self._n_segs, dtype=np.uint64), n_chunk)
            kk = np.tile(np.arange(n_chunk, dtype=np.uint64), self._n_segs)
            self._iov_dv = jj * np.uint64(N * seg) + kk * np.uint64(chunk)
            self._iov_do = jj * np.uint64(seg) + kk * np.uint64(chunk)
            self._iov_per = self._n_segs * n_chunk
        return self._iov_dv, self._iov_do, self._iov_per

    def _make_iovs(self, slot: int, block_id: int):
        """块 ↔ slot 的 IOVec（每 512KB 逻辑段按 _CHUNK 细分，规避 NDS 大条目缺陷）。"""
        return self._make_iovs_multi([(slot, block_id)])

    def _make_iovs_multi(self, pairs: list):
        """多块合一 IOVec（numpy 向量化）：pairs = [(slot, block_id), ...]，块序即 pairs 序。

        64 块 = 229376 条，原 Python 三重循环约百 ms 级（E8 归因：host 侧 ~288ms/批
        的大头），向量化后降到 ms 级：模板增量一次预计算，每批两次广播加法。
        """
        dv, do, per = self._iov_templates()
        m = len(pairs)
        iovs = (_UmmNdsIOVec * (per * m))()
        arr = np.frombuffer(iovs, dtype=self._IOV_DT).reshape(m, per)
        slots = np.fromiter((s for s, _ in pairs), dtype=np.uint64, count=m)
        bids = np.fromiter((b for _, b in pairs), dtype=np.uint64, count=m)
        arr["vaddr"] = np.uint64(self._kv_base) \
            + bids[:, None] * np.uint64(self._seg_bytes) + dv[None, :]
        arr["length"] = np.uint64(self._CHUNK)
        arr["offset"] = np.uint64(self._ssd_base) \
            + slots[:, None] * np.uint64(self._block_bytes) + do[None, :]
        return iovs

    def _umm_write_blocks(self, pairs: list):
        torch.npu.synchronize()   # 护栏：一次，覆盖整批
        iovs = self._make_iovs_multi(pairs)
        rc = self._umm.ssd_pool_batch_write(self._umm_pool, iovs, len(iovs))
        assert rc == 0, f"ssd_pool_batch_write rc={rc} ({len(pairs)} blocks)"

    def _umm_read_blocks(self, pairs: list):
        torch.npu.synchronize()   # 护栏：一次，覆盖整批
        iovs = self._make_iovs_multi(pairs)
        rc = self._umm.ssd_pool_batch_read(self._umm_pool, iovs, len(iovs))
        assert rc == 0, f"ssd_pool_batch_read rc={rc} ({len(pairs)} blocks)"

    def _umm_write(self, slot: int, block_id: int):
        torch.npu.synchronize()   # 护栏：DMA 前排空 torch kernel
        iovs = self._make_iovs(slot, block_id)
        rc = self._umm.ssd_pool_batch_write(self._umm_pool, iovs, len(iovs))
        assert rc == 0, f"ssd_pool_batch_write rc={rc} (slot={slot} block={block_id})"

    def _umm_read(self, slot: int, block_id: int):
        torch.npu.synchronize()   # 护栏：DMA 前排空 torch kernel
        iovs = self._make_iovs(slot, block_id)
        rc = self._umm.ssd_pool_batch_read(self._umm_pool, iovs, len(iovs))
        assert rc == 0, f"ssd_pool_batch_read rc={rc} (slot={slot} block={block_id})"

    def close(self):
        if self.backend == "nds" and getattr(self, "_umm_pool", None):
            self._umm.ssd_pool_destroy(self._umm_pool)
            self._umm_pool = None
