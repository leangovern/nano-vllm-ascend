# SPDX-License-Identifier: Apache-2.0
"""UMM KV offload 性能基准（Phase D 配套，设计见 docs/性能基准实验设计.md）

用法（容器内，仓库根目录）：
    python3 bench_offload.py e2     # 基线延迟（offload 关，上下文梯度）
    python3 bench_offload.py e3     # 常驻开销（offload 开、容量充足、零 spill）
    python3 bench_offload.py e4     # 收益实验（HBM命中 / SSD restore / 重算 三向 TTFT）
    python3 bench_offload.py e5     # 稀疏每步开销（gather / gather-remap 占 decode 步时比例）
    python3 bench_offload.py e7sparse # 稀疏度扫描（topk 34/17/8/4/0 的 TPOT/吞吐曲线）

env（与 test_sparse.py 同口径）：
    BACKEND 文件内常量；ENFORCE_EAGER=0 NUM_KV_BLOCKS=300 HCCL_PORT=28123 → 图模式（E6）
输出：stdout 表格 + bench_result_<mode>.json
"""
import json
import os
import sys
import time
import types

import torch

MODEL_PATH = "/root/vllmworkspace/models/Qwen3-0.6B"
BACKEND = "host"          # "host" | "nds"

ENFORCE_EAGER = os.getenv("ENFORCE_EAGER", "1") == "1"
NUM_KV_BLOCKS = int(os.getenv("NUM_KV_BLOCKS", "80" if ENFORCE_EAGER else "300"))

UNIT = ("人工智能的发展历史可以追溯到二十世纪五十年代。"
        "从图灵测试到达特茅斯会议，从专家系统到深度学习，")


def _make_llm(offload: bool, port_delta: int = 0, capacity: int = 128,
              num_blocks: int | None = None, window_blocks: int = 0):
    from nanovllm import LLM
    return LLM(MODEL_PATH,
               enforce_eager=ENFORCE_EAGER,
               num_kvcache_blocks=num_blocks or NUM_KV_BLOCKS,
               max_model_len=16384,
               skip_warmup=True,
               hccl_port=int(os.getenv("HCCL_PORT", "28000")) + port_delta,
               kv_offload_enable=offload,
               kv_offload_backend=BACKEND,
               kv_offload_capacity_blocks=capacity,
               kv_offload_ssd_spec="nds:0+0x40000000",
               kv_sparse_window_blocks=window_blocks)


def _greedy(max_tokens=32):
    from nanovllm import SamplingParams
    return SamplingParams(temperature=0.0, max_tokens=max_tokens)


def _timed_run(llm, prompt, sp, max_steps=128):
    """手动 step 计时：ttft = 首步（含 prefill）耗时；tpot = 后续步均耗时。"""
    from nanovllm.engine.sequence import SequenceStatus
    llm.add_request(prompt, sp)
    seq = llm.scheduler.waiting[-1]
    ttft, dec_ms, n = None, [], 0
    t_start = time.perf_counter()
    for _ in range(max_steps):
        t0 = time.perf_counter()
        outputs, _ = llm.step()
        dt = (time.perf_counter() - t0) * 1e3
        if ttft is None:
            ttft = dt
        else:
            dec_ms.append(dt)
        n = len(seq.completion_token_ids)
        if seq.status == SequenceStatus.FINISHED:
            break
    total = (time.perf_counter() - t_start) * 1e3
    tpot = sum(dec_ms) / len(dec_ms) if dec_ms else 0.0
    return {"ttft_ms": round(ttft or 0, 2), "tpot_ms": round(tpot, 2),
            "prompt_tokens": seq.num_prompt_tokens, "gen_tokens": n,
            "total_ms": round(total, 2)}


def _prompt(n_tokens: int) -> str:
    # UNIT ≈ 40 token/遍，粗对齐目标长度
    return UNIT * max(1, n_tokens // 40) + " 请用一句话总结上文。"


# ============================================================
# E2：基线延迟（offload 关）
# ============================================================
def test_e2(lengths=(2048, 4096, 8708)):
    rows = []
    llm = _make_llm(offload=False)
    _timed_run(llm, _prompt(512), _greedy(max_tokens=2))   # warmup：剔除首跑 JIT/初始化污染
    for L in lengths:
        r = _timed_run(llm, _prompt(L), _greedy())
        r["target_len"] = L
        rows.append(r)
        print(f"[E2] len~{L:>5} 实际{r['prompt_tokens']:>6} tok | "
              f"TTFT {r['ttft_ms']:>9.2f} ms | TPOT {r['tpot_ms']:>7.2f} ms")
    llm.exit()
    _dump("e2", rows)


# ============================================================
# E3：常驻开销（offload 开、容量充足、零 spill）
# ============================================================
def test_e3(lengths=(2048, 4096, 8708)):
    rows = []
    llm = _make_llm(offload=True, capacity=256)   # 容量 ≫ 需求 → 无 spill
    _timed_run(llm, _prompt(512), _greedy(max_tokens=2))   # warmup
    for L in lengths:
        r = _timed_run(llm, _prompt(L), _greedy())
        r["target_len"] = L
        rows.append(r)
        print(f"[E3] len~{L:>5} 实际{r['prompt_tokens']:>6} tok | "
              f"TTFT {r['ttft_ms']:>9.2f} ms | TPOT {r['tpot_ms']:>7.2f} ms")
    st = dict(llm.offloader.stats) if llm.offloader else {}
    print(f"[E3] offloader stats（应全 0）: {st}")
    rows.append({"offloader_stats": st})
    llm.exit()
    _dump("e3", rows)


# ============================================================
# E4：收益实验（HBM 命中 / SSD restore / 无缓存重算 三向 TTFT）
# 注：eager 小池专属（图模式受 Scatter tiling 约束不能小池）
# ============================================================
def test_e4(n_fill=120):
    # 设计要点（v2）：
    # ① 前缀必须长（~6300 tok/25 整块），否则 eager 单步固定成本(~73ms)掩盖 prefill 差异
    # ② filler 短而多（~1200 tok×120），只搅动 HBM 小池
    # ③ SSD 容量(1024) ≫ 搅动量(~600 块)，保证前缀在 SSD 存活、restore 真实发生
    prefix = UNIT * 300                    # ~6300 token 前缀（25 整块）
    qA = prefix + " 请用一句话总结上文。"
    qB = prefix + " 请列举上文提到的三个关键节点。"
    fillers = [(f"请展开论述第{i}个话题。" + UNIT * 30) for i in range(n_fill)]
    small = dict(num_blocks=65)            # HBM 小池：64 可用 + 1 dummy

    results = {}

    # A：HBM 命中（offload 关，无挤出，qB 直接吃前缀缓存）
    llmA = _make_llm(offload=False, port_delta=0, **small)
    _timed_run(llmA, qA, _greedy())
    r = _timed_run(llmA, qB, _greedy())
    results["hbm_hit_ttft_ms"] = r["ttft_ms"]
    print(f"[E4-A] HBM 命中    qB TTFT = {r['ttft_ms']:.2f} ms")
    llmA.exit()

    # B：无缓存重算（offload 关，filler 挤出前缀后 qB 全量重算）
    llmB = _make_llm(offload=False, port_delta=1, **small)
    _timed_run(llmB, qA, _greedy())
    for f in fillers:
        _timed_run(llmB, f, _greedy(max_tokens=1))
    r = _timed_run(llmB, qB, _greedy())
    results["recompute_ttft_ms"] = r["ttft_ms"]
    print(f"[E4-B] 无缓存重算  qB TTFT = {r['ttft_ms']:.2f} ms")
    llmB.exit()

    # C：SSD restore（offload 开，同样挤出，qB 前缀从 SSD 读回）
    llmC = _make_llm(offload=True, port_delta=2, capacity=1024, **small)  # SSD ≫ HBM，前缀不被逐
    _timed_run(llmC, qA, _greedy())
    for f in fillers:
        _timed_run(llmC, f, _greedy(max_tokens=1))
    r = _timed_run(llmC, qB, _greedy())
    st = dict(llmC.offloader.stats)
    results["ssd_restore_ttft_ms"] = r["ttft_ms"]
    results["offloader_stats"] = st
    print(f"[E4-C] SSD restore qB TTFT = {r['ttft_ms']:.2f} ms | stats={st}")
    llmC.exit()

    if results.get("ssd_restore_ttft_ms") and results.get("recompute_ttft_ms"):
        speedup = results["recompute_ttft_ms"] / results["ssd_restore_ttft_ms"]
        results["restore_vs_recompute_speedup"] = round(speedup, 2)
        # 盈亏平衡：每块重算边际成本 vs 每块 restore 成本（25 整块前缀）
        nb = 25
        recompute_per_blk = max(0.0, results["recompute_ttft_ms"] - results["hbm_hit_ttft_ms"]) / nb
        results["recompute_cost_per_block_ms"] = round(recompute_per_blk, 2)
        print(f"[E4] restore 相对重算加速比 = {speedup:.2f}x "
              f"(HBM命中 {results['hbm_hit_ttft_ms']:.2f} ms 为理想下界)")
        # E8/E9 后 nds restore 口径：合一读 64 块 4.71 ms/块（5.8GB/s），
        # 加写回与杂项按 ~10 ms/块估（旧口径 73+78 ms/块已过时）
        restore_blk = 10.0
        print(f"[E4] 盈亏平衡: 重算 {recompute_per_blk:.2f} ms/块 vs restore ~{restore_blk:.0f} ms/块（nds, E8/E9 后）"
              f" → {'restore 更优' if recompute_per_blk > restore_blk else '重算更优（小模型 eager 固定成本主导）'}")
    _dump("e4", results)


# ============================================================
# E5：稀疏每步开销（gather-all / gather-remap 占 decode 步时比例）
# ============================================================
def test_e5(mode="gather"):
    from nanovllm.engine.sequence import SequenceStatus
    from nanovllm.engine.sparse_retriever import SparseRetriever

    prompt = UNIT * 300 + " 请用一句话总结上文。"    # ~12000 tok（34 整块）
    # 注意：nds 单 qp 约束下同进程第二个实例重连 RPC 会挂 qp_id=4，
    # 两种模式必须分进程跑（e5gather / e5remap），中间重启 rpc_server
    for mode in (mode,):
        win = 64 if mode == "remap" else 0
        llm = _make_llm(offload=True, port_delta=0 if mode == "gather" else 1,
                        capacity=64, num_blocks=max(NUM_KV_BLOCKS, 128),
                        window_blocks=win)
        bm = llm.scheduler.block_manager
        rt = SparseRetriever(llm.offloader, topk_blocks=0, selector="all",
                             window_ids=list(bm.window_block_ids) if win else None,
                             dummy_id=bm.num_blocks)
        llm.add_request(prompt, _greedy())
        seq = llm.scheduler.waiting[-1]
        offloaded, step_ms, gather_ms = False, [], []
        for _ in range(64):
            remapped = False
            if offloaded and seq.status == SequenceStatus.RUNNING:
                if mode == "remap":
                    rt.gather_remap(seq); remapped = True
            t0 = time.perf_counter()
            outputs, _ = llm.step()
            step_ms.append((time.perf_counter() - t0) * 1e3)
            if remapped:
                rt.unmap(seq)
            if offloaded and seq.status == SequenceStatus.RUNNING:
                if mode == "gather":
                    _, ms = rt.gather(seq, bm)
                    gather_ms.append(ms)
            if seq.status == SequenceStatus.RUNNING and not offloaded:
                rt.offload_seq(seq, bm)
                offloaded = True
            if seq.status == SequenceStatus.FINISHED:
                break
        st = dict(rt.stats)
        dec_step = sum(step_ms[2:]) / max(1, len(step_ms) - 2)
        g_step = st["gather_ms"] / max(1, st["gather"])
        ratio = g_step / dec_step * 100 if dec_step else 0
        print(f"[E5-{mode}] decode 步均 {dec_step:.2f} ms | "
              f"gather 步均 {g_step:.2f} ms（{st['gather']} 步/{st['gather_blocks']} 块）| "
              f"占比 {ratio:.1f}%")
        llm.exit()
        _dump(f"e5_{mode}", {"decode_step_ms": round(dec_step, 2),
                             "gather_step_ms": round(g_step, 2),
                             "ratio_pct": round(ratio, 1), "stats": st})


# ============================================================
# E7S：稀疏度扫描——固定长序列，取回比例 100%→0% 的 TPOT/吞吐曲线
# 口径：step_ms 含 gather_remap + step + unmap（取回开销计入 TPOT）。
# 注意：topk < 全块数时 dummy 块参与 attention，输出文本不可信——
#       本实验只测性能，不测精度（精度待真 selector 接入）。
# ============================================================
def test_e7sparse(topks=(34, 17, 8, 4, 0), steps=32):
    from nanovllm.engine.sequence import SequenceStatus
    from nanovllm.engine.sparse_retriever import SparseRetriever

    prompt = UNIT * 300 + " 请用一句话总结上文。"    # ~12000 tok（数十整块，按实际 hn 计）
    llm = _make_llm(offload=True, port_delta=3, capacity=64,
                    num_blocks=max(NUM_KV_BLOCKS, 128), window_blocks=64)
    bm = llm.scheduler.block_manager
    rt = SparseRetriever(llm.offloader, topk_blocks=0, selector="all",
                         window_ids=list(bm.window_block_ids),
                         dummy_id=bm.num_blocks)
    rows = []
    for tk in topks:
        llm.add_request(prompt, _greedy(max_tokens=steps + 4))
        seq = llm.scheduler.waiting[-1]
        offloaded, step_ms = False, []
        g0 = dict(rt.stats)
        hn = 0
        while len(step_ms) < steps:
            if seq.status == SequenceStatus.RUNNING and not offloaded:
                rt.offload_seq(seq, bm)
                offloaded = True
                hn = sum(1 for h, _ in rt.seq_hashes[id(seq)] if h != -1)  # 已下沉整块数
            # recency 式确定性选择：最近 tk 个整块（oracle 占位，仅造取回负载）
            do_remap = (offloaded and tk > 0
                        and seq.status == SequenceStatus.RUNNING)
            idxs = list(range(max(0, hn - tk), hn)) if do_remap else None
            t0 = time.perf_counter()
            if do_remap:
                rt.gather_remap(seq, block_idx_list=idxs)
            outputs, _ = llm.step()
            dt = (time.perf_counter() - t0) * 1e3
            if do_remap:
                rt.unmap(seq)
            if seq.status == SequenceStatus.FINISHED:
                break
            step_ms.append(dt)
        g1 = dict(rt.stats)
        nst = max(1, len(step_ms))
        nblk = (g1["gather_blocks"] - g0["gather_blocks"]) / nst
        gms = (g1["gather_ms"] - g0["gather_ms"]) / nst
        tpot = sum(step_ms[2:]) / max(1, len(step_ms) - 2)
        thr = 1000.0 / tpot if tpot else 0.0
        pct = tk / hn * 100 if hn else 0.0
        rows.append({"topk": tk, "full_blocks": hn, "fetch_pct": round(pct, 1),
                     "tpot_ms": round(tpot, 2), "throughput_tok_s": round(thr, 1),
                     "gather_blocks_per_step": round(nblk, 2),
                     "gather_ms_per_step": round(gms, 2)})
        print(f"[E7S] topk={tk:>2}/{hn} ({pct:5.1f}%) | TPOT {tpot:7.2f} ms | "
              f"吞吐 {thr:6.1f} tok/s | gather {nblk:5.2f} 块/步 {gms:7.2f} ms/步")
    llm.exit()
    _dump("e7sparse", rows)


def _dump(name, obj):
    fn = f"bench_result_{name}.json"
    with open(fn, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print(f"[dump] {fn}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("e2", "all"):
        test_e2()
    if which in ("e3", "all"):
        test_e3()
    if which in ("e4", "all"):
        test_e4()
    if which in ("e5", "e5gather"):
        test_e5("gather")
    elif which == "e5remap":
        test_e5("remap")
    elif which == "e7sparse":
        test_e7sparse()
    elif which == "all":
        print("[warn] all 模式下 e5 只跑 gather（remap 需单独进程: python3 bench_offload.py e5remap）")
        test_e5("gather")
    print("== 指定基准全部完成 ==")
