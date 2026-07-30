# SPDX-License-Identifier: Apache-2.0
"""UMM/NDS 纯数据搬运性能基准（不含推理）

直接驱动 KvOffloader 的 nds 数据面（_umm_write/_umm_read），绕过 hash 簿记/LRU，
测量 spill（HBM→SSD 写）与 gather（SSD→HBM 读）的延迟/带宽随批量规模的曲线。

用法（容器内，仓库根目录，先按纪律起 rpc_server）：
    python3 tools/nds_diag/bench_io.py                # 全量（write+read，批量 1~64）
    python3 tools/nds_diag/bench_io.py write          # 只测写
    N_BLOCKS=32 ROUNDS=5 python3 tools/nds_diag/bench_io.py read

输出：stdout 表格 + bench_io_result.json
"""
import json
import os
import sys
import time
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

MAX_BLOCKS = int(os.getenv("MAX_BLOCKS", "64"))      # 池/张量规模（块）
ROUNDS = int(os.getenv("ROUNDS", "3"))
SIZES = [int(x) for x in os.getenv("SIZES", "1,2,4,8,16,32,64").split(",")]


def make_offloader():
    """构造最小 config 的 nds 后端 KvOffloader + 同几何假 kv_cache。"""
    from nanovllm.engine.kv_offloader import KvOffloader
    cfg = types.SimpleNamespace(
        kv_offload_backend="nds",
        kv_offload_capacity_blocks=MAX_BLOCKS,
        kv_offload_ssd_spec="nds:0+0x40000000",
    )
    off = KvOffloader(cfg)
    # Qwen3-0.6B 几何：(2, 28, N, 256, 1024) bf16 → 28MiB/块
    kv = torch.empty((2, 28, MAX_BLOCKS, 256, 1024), dtype=torch.bfloat16, device="npu")
    kv.uniform_()                       # 内容无所谓，防全零优化路径
    off.bind_kv_cache(kv)
    return off


def bench_direction(off, direction: str):
    """direction: 'write' | 'read' | 'writeb' | 'readb'（带 b = 多块合一 batch 调用）。"""
    batch = direction.endswith("b")
    if batch:
        fn_multi = off._umm_write_blocks if direction == "writeb" else off._umm_read_blocks
    else:
        fn = off._umm_write if direction == "write" else off._umm_read
    blk_mb = off._block_bytes / 1024 / 1024
    rows = []
    for n in SIZES:
        if n > MAX_BLOCKS:
            continue
        samples = []
        for r in range(ROUNDS):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            if batch:
                fn_multi([(i, i) for i in range(n)])   # 合一：一次同步+一次 batch
            else:
                for i in range(n):
                    fn(i, i)                # slot=i, block_id=i（裸数据面，无簿记）
            torch.npu.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
        med = samples[len(samples) // 2]
        per_blk = med / n
        bw = n * blk_mb / (med / 1e3) / 1024      # GB/s
        rows.append({"dir": direction, "blocks": n, "total_ms": round(med, 1),
                     "ms_per_block": round(per_blk, 2), "GBps": round(bw, 3),
                     "all_ms": [round(s, 1) for s in samples]})
        print(f"[{direction:>5}] {n:>3} 块 ({n*blk_mb:>7.0f} MB) | "
              f"总 {med:>9.1f} ms | {per_blk:>6.2f} ms/块 | {bw:>6.3f} GB/s | 各轮 {rows[-1]['all_ms']}")
    return rows


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    off = make_offloader()
    print(f"[info] 块大小 {off._block_bytes/1024/1024:.1f} MB，段 {off._n_segs}，"
          f"chunk={off._CHUNK} B，池 {MAX_BLOCKS} 块，rounds={ROUNDS}")
    results = []
    if which in ("write", "all"):
        results += bench_direction(off, "write")
    if which in ("writeb", "all"):
        results += bench_direction(off, "writeb")
    if which in ("read", "all"):
        results += bench_direction(off, "read")
    if which in ("readb", "all"):
        results += bench_direction(off, "readb")
    off.close()
    with open("bench_io_result.json", "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("[dump] bench_io_result.json")


if __name__ == "__main__":
    main()
