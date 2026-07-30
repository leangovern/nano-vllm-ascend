# SPDX-License-Identifier: Apache-2.0
"""二分诊断 v2：完全复刻 demo_e2e_nds.py 已验证形态的最小 IO 测试。

单 arena（aclrtMalloc HUGE_ONLY 一次申请、一次注册），写源=arena+0，
读回=arena+16MB，单次 IO=1MB（UMM_NDS_MAX_IO 以内）。

用法（容器内，env_nds.sh 已 source，rpc_server 已起，无其他 NDS 客户端）：
    python3 test_mem_reg.py           # arena 模式（demo 形态，应先 PASS）
    python3 test_mem_reg.py twobuf    # 双 buffer 对照（验证多段独立注册）

判读：
  arena PASS + twobuf FAIL → 库的多段独立注册寻址有坑 → UMM 侧改单段大注册
  arena FAIL               → 环境/基准退化 → 回 demo_e2e_nds.py --probe 对比
"""
import ctypes
import os
import sys

import numpy as np

LIBUMM = os.environ.get("UMM_CLIENT_LIB", "libumm.so")
SPEC = os.environ.get("NDS_SPEC", "nds:0+0x40000000").encode()
ARENA = 64 << 20        # 64MB arena
OFF_SRC = 0
OFF_DST = 16 << 20      # 读回区在 arena 内偏移 16MB
IO = 1 << 20            # 1MB，不超过 UMM_NDS_MAX_IO
CAP = 64 << 20

c = ctypes


def load_umm():
    L = c.CDLL(LIBUMM)
    L.ssd_pool_create.restype = c.c_void_p
    L.ssd_pool_create.argtypes = []
    L.ssd_pool_destroy.restype = None
    L.ssd_pool_destroy.argtypes = [c.c_void_p]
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
    return L


def acl_alloc(acl, size):
    p = c.c_void_p()
    assert acl.aclrtMalloc(ctypes.byref(p), size, 1) == 0   # HUGE_ONLY
    return p


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "arena"
    L = load_umm()
    pool = L.ssd_pool_create()
    assert pool
    rc = L.ssd_pool_add_device(pool, SPEC, CAP)
    assert rc == 0, f"add_device rc={rc}"

    acl = c.CDLL("libascendcl.so")
    acl.aclrtMalloc.restype = c.c_int
    acl.aclrtMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t, c.c_int]
    acl.aclrtMemcpy.restype = c.c_int
    acl.aclrtMemcpy.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t,
                                c.c_int]

    # 位置编码 pattern：(pos<<8)|0xA5
    pat = (np.arange(IO // 8, dtype=np.uint64) << 8) | 0xA5

    if mode == "arena":
        arena = acl_alloc(acl, ARENA)
        assert L.ssd_pool_register_dev_mem(pool, arena, ARENA) == 0
        src = c.c_void_p(arena.value + OFF_SRC)
        dst = c.c_void_p(arena.value + OFF_DST)
    elif mode == "torch":
        # torch_npu 分配器显存（kv_cache 的形态）：单块大张量一次注册
        import torch
        import torch_npu  # noqa: F401
        t = torch.zeros(ARENA, dtype=torch.uint8).npu()
        torch.npu.synchronize()
        base = t.data_ptr()
        print(f"[torch] data_ptr={base:#x} %4096={base % 4096}")
        assert L.ssd_pool_register_dev_mem(pool, c.c_void_p(base), ARENA) == 0
        src = c.c_void_p(base + OFF_SRC)
        dst = c.c_void_p(base + OFF_DST)
    else:  # twobuf：两个独立注册段
        b1 = acl_alloc(acl, ARENA // 2)
        b2 = acl_alloc(acl, ARENA // 2)
        assert L.ssd_pool_register_dev_mem(pool, b1, ARENA // 2) == 0
        assert L.ssd_pool_register_dev_mem(pool, b2, ARENA // 2) == 0
        src, dst = b1, b2

    # 写源填充 pattern
    assert acl.aclrtMemcpy(src, IO, pat.ctypes.data, IO, 1) == 0   # H2D

    voff = c.c_uint64(0)
    assert L.ssd_pool_alloc(pool, CAP, ctypes.byref(voff)) == 0

    print(f"[{mode}] pwrite 1MB ...")
    assert L.ssd_pool_pwrite(pool, voff.value, IO, src) == 0
    print(f"[{mode}] pread 1MB ...")
    assert L.ssd_pool_pread(pool, voff.value, IO, dst) == 0

    got = np.zeros(IO // 8, dtype=np.uint64)
    assert acl.aclrtMemcpy(got.ctypes.data, IO, dst, IO, 2) == 0   # D2H

    ok = np.array_equal(got, pat)
    print(f"[{mode}] {'PASS: 数据逐字节一致' if ok else 'FAIL'}")
    if not ok:
        diff = np.nonzero(got != pat)[0]
        print(f"  首差 idx={diff[0]}, got={got[diff[0]]:#x}, want={pat[diff[0]]:#x}")
        print(f"  读回全零? {np.all(got == 0)}")
    L.ssd_pool_destroy(pool)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
