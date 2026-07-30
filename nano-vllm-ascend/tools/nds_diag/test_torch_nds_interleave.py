# SPDX-License-Identifier: Apache-2.0
"""最小复现 v2：准 t1t2 形态 —— torch 计算 kernel 与 NDS DMA 交替。

默认就是 t1t2 挂死现场的形态：
  2GB torch_npu 大区域一次注册 + 56 段×512KB batch 写/读 + matmul 交替（无同步）。

环境变量可调：
  ARENA_MB=2048   注册区域大小（MB）   —— 差异项①：区域规模
  N_SEGS=56       batch 段数           —— 差异项②：IO 形式
  SEG_KB=512      每段大小（KB）
  --single        回退单发 1MB pread/pwrite（旧形态，对照）
  --sync          IO 前加 torch.npu.synchronize()

用法（容器内，env_nds.sh 已 source，rpc_server 已起，无其他客户端）：
  python3 test_torch_nds_interleave.py              # 准 t1t2 形态
  ARENA_MB=64 python3 test_torch_nds_interleave.py  # 小区域对照
  N_SEGS=1 SEG_KB=1024 python3 test_torch_nds_interleave.py   # 单段对照
"""
import ctypes
import os
import sys

import numpy as np

LIBUMM = os.environ.get("UMM_CLIENT_LIB", "libumm.so")
SPEC = os.environ.get("NDS_SPEC", "nds:0+0x40000000").encode()
ARENA = int(os.environ.get("ARENA_MB", "2048")) << 20
CAP = ARENA
N_SEGS = int(os.environ.get("N_SEGS", "56"))
SEG = int(os.environ.get("SEG_KB", "512")) << 10
IO = 1 << 20
c = ctypes

SYNC = "--sync" in sys.argv
SINGLE = "--single" in sys.argv
ROUNDS = 5


class IOVec(c.Structure):
    _fields_ = [("vaddr", c.c_void_p), ("length", c.c_uint64),
                ("offset", c.c_uint64)]


def main():
    import torch
    import torch_npu  # noqa: F401

    L = c.CDLL(LIBUMM)
    L.ssd_pool_create.restype = c.c_void_p
    L.ssd_pool_add_device.restype = c.c_int
    L.ssd_pool_add_device.argtypes = [c.c_void_p, c.c_char_p, c.c_uint64]
    L.ssd_pool_alloc.restype = c.c_int
    L.ssd_pool_alloc.argtypes = [c.c_void_p, c.c_uint64, c.POINTER(c.c_uint64)]
    L.ssd_pool_register_dev_mem.restype = c.c_int
    L.ssd_pool_register_dev_mem.argtypes = [c.c_void_p, c.c_void_p, c.c_uint64]
    L.ssd_pool_pread.restype = c.c_int
    L.ssd_pool_pread.argtypes = [c.c_void_p, c.c_uint64, c.c_uint64, c.c_void_p]
    L.ssd_pool_pwrite.restype = c.c_int
    L.ssd_pool_pwrite.argtypes = [c.c_void_p, c.c_uint64, c.c_uint64, c.c_void_p]
    L.ssd_pool_batch_read.restype = c.c_int
    L.ssd_pool_batch_read.argtypes = [c.c_void_p, c.POINTER(IOVec), c.c_size_t]
    L.ssd_pool_batch_write.restype = c.c_int
    L.ssd_pool_batch_write.argtypes = [c.c_void_p, c.POINTER(IOVec), c.c_size_t]
    L.ssd_pool_destroy.restype = None
    L.ssd_pool_destroy.argtypes = [c.c_void_p]

    pool = L.ssd_pool_create()
    assert pool and L.ssd_pool_add_device(pool, SPEC, CAP) == 0

    arena = torch.zeros(ARENA, dtype=torch.uint8).npu()
    torch.npu.synchronize()
    base = arena.data_ptr()
    print(f"arena={base:#x} size={ARENA >> 20}MB segs={N_SEGS}x{SEG >> 10}KB "
          f"sync={SYNC} single={SINGLE}", flush=True)
    assert L.ssd_pool_register_dev_mem(pool, c.c_void_p(base), ARENA) == 0
    voff = c.c_uint64(0)
    assert L.ssd_pool_alloc(pool, CAP, ctypes.byref(voff)) == 0

    a = torch.randn(4096, 4096, dtype=torch.float16).npu()
    b = torch.randn(4096, 4096, dtype=torch.float16).npu()
    torch.npu.synchronize()

    blk = N_SEGS * SEG                      # 一个"块"的字节数（28MB @56×512K）
    dst_base = base + blk                   # 读回区紧跟写源区
    tag = (np.arange(SEG // 8, dtype=np.uint64) << 8) | 0x5A

    def fill_src(r):
        # 每段填 (r+1) 起始的递增 pattern，段间可区分
        for j in range(N_SEGS):
            t = torch.from_numpy(tag + j + r * 100).npu()
            arena[j * SEG:(j + 1) * SEG].copy_(t.view(torch.uint8))

    def verify_dst(r):
        got = arena[blk: blk + blk].cpu().view(torch.uint64).numpy()
        for j in range(N_SEGS):
            want = tag + j + r * 100
            if not np.array_equal(got[j * SEG // 8:(j + 1) * SEG // 8], want):
                bad = np.nonzero(
                    got[j * SEG // 8:(j + 1) * SEG // 8] != want)[0]
                return f"FAIL seg{j} idx{bad[0]}"
        return "PASS"

    def do_write(r):
        if SINGLE:
            return L.ssd_pool_pwrite(pool, voff.value, IO, c.c_void_p(base))
        iovs = (IOVec * N_SEGS)()
        for j in range(N_SEGS):
            iovs[j].vaddr = base + j * SEG
            iovs[j].length = SEG
            iovs[j].offset = voff.value + j * SEG
        return L.ssd_pool_batch_write(pool, iovs, N_SEGS)

    def do_read(r):
        if SINGLE:
            return L.ssd_pool_pread(pool, voff.value, IO, c.c_void_p(dst_base))
        iovs = (IOVec * N_SEGS)()
        for j in range(N_SEGS):
            iovs[j].vaddr = dst_base + j * SEG
            iovs[j].length = SEG
            iovs[j].offset = voff.value + j * SEG
        return L.ssd_pool_batch_read(pool, iovs, N_SEGS)

    for r in range(ROUNDS):
        print(f"--- round {r}: matmul x10 (异步) ---", flush=True)
        for _ in range(10):
            a = a @ b
        if SYNC:
            torch.npu.synchronize()

        fill_src(r)
        if SYNC:
            torch.npu.synchronize()
        rc = do_write(r)
        print(f"--- round {r}: write rc={rc} ---", flush=True)
        assert rc == 0
        rc = do_read(r)
        print(f"--- round {r}: read rc={rc} ---", flush=True)
        assert rc == 0
        torch.npu.synchronize()
        res = "PASS" if SINGLE else verify_dst(r)
        print(f"--- round {r}: {res} ---", flush=True)
        assert res == "PASS"

    print(f"== 全部 {ROUNDS} 轮通过 ==")
    L.ssd_pool_destroy(pool)


if __name__ == "__main__":
    main()
