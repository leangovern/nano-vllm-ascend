# SPDX-License-Identifier: Apache-2.0
"""Phase C 验证：HiSparse 稀疏取回通路（SparseRetriever）。

用法（容器内，仓库根目录）：
    python3 test_sparse.py s1     # 单元：offload→污染→gather→逐字节（秒级，无需模型）
    python3 test_sparse.py s2     # 端到端：基线 vs 下沉+每步gather-all 逐字一致
    python3 test_sparse.py s3     # 性能：gather 延迟 vs topk 梯度报告
    python3 test_sparse.py all

真 SSD 通路：把 BACKEND 改为 "nds"（env_nds.sh + rpc_server 就绪）。
"""
import os
import sys
import types

import torch

MODEL_PATH = "/root/vllmworkspace/models/Qwen3-0.6B"
BACKEND = "host"          # "host" | "nds"

# 长 prompt：~12000 token（48 个整块），供 topk 梯度
PREFIX = ("人工智能的发展历史可以追溯到二十世纪五十年代。"
          "从图灵测试到达特茅斯会议，从专家系统到深度学习，") * 300
PROMPT = PREFIX + " 请用一句话总结上文。"


# ============================================================
# S1：单元级（offload → 污染 → gather → KV 逐字节）
# ============================================================
def test_s1():
    from nanovllm.engine.block_manager import BlockManager
    from nanovllm.engine.sequence import Sequence
    from nanovllm.engine.kv_offloader import KvOffloader
    from nanovllm.engine.sparse_retriever import SparseRetriever

    BS, NBLK, L, HD = 4, 8, 2, 2
    cfg = types.SimpleNamespace(kv_offload_backend="host",
                                kv_offload_capacity_blocks=16,
                                kv_offload_ssd_spec="")
    off = KvOffloader(cfg)
    kv = torch.zeros(2, L, NBLK, BS, HD, dtype=torch.float32)
    off.bind_kv_cache(kv)
    bm = BlockManager(NBLK, BS)
    bm.offloader = off
    rt = SparseRetriever(off, topk_blocks=0, selector="all")

    tokensA = list(range(10, 10 + 3 * BS))          # 3 整块
    seqA = Sequence(tokensA, block_size=BS)
    bm.allocate(seqA)
    for j, bid in enumerate(seqA.block_table):
        kv[:, :, bid] = float(j + 1)
    snaps = [kv[:, :, bid].clone() for bid in seqA.block_table]

    rt.offload_seq(seqA, bm)
    assert off.stats["spill"] == 3, off.stats

    for bid in seqA.block_table:                     # 污染 HBM
        kv[:, :, bid] = -99.0

    cnt, ms = rt.gather(seqA, bm)                    # gather-all
    assert cnt == 3, cnt
    for bid, snap in zip(seqA.block_table, snaps):
        assert torch.equal(kv[:, :, bid], snap), "KV 逐字节不一致"

    # selector 形态
    rt2 = SparseRetriever(off, topk_blocks=2, selector="recency")
    assert rt2.select(3) == [1, 2]
    rt3 = SparseRetriever(off, topk_blocks=2, selector="random")
    assert len(rt3.select(3)) == 2
    print(f"[S1 PASS] offload/gather 3 块逐字节一致, gather={ms:.2f}ms, "
          f"selector 形态正确")


# ============================================================
# 端到端公共：手动 step 驱动 + 稀疏取回
# ============================================================
def _run_sparse(llm, prompt, sp, gather_per_step=True, max_steps=64):
    """手动步进：prefill 完成后 offload_seq，之后每步 gather-all。"""
    from nanovllm.engine.sparse_retriever import SparseRetriever
    from nanovllm.engine.sequence import SequenceStatus

    bm = llm.scheduler.block_manager
    rt = SparseRetriever(llm.offloader, topk_blocks=0, selector="all") \
        if llm.offloader is not None else None   # 基线组无 offloader，纯跑
    llm.add_request(prompt, sp)
    seq = llm.scheduler.waiting[-1]
    offloaded = False
    out_ids = []
    for _ in range(max_steps):
        if gather_per_step and rt and offloaded and seq.status == SequenceStatus.RUNNING:
            rt.gather(seq, bm)
        outputs, _ = llm.step()
        if rt and seq.status == SequenceStatus.RUNNING and not offloaded:
            rt.offload_seq(seq, bm)      # prefill 完成 → 下沉全部整块
            offloaded = True
        # outputs 元素为 4 元组 (sid, completion_token_ids, num_prompt, num_cached)，
        # 且 completion_token_ids 是累计快照，每步直接取快照即可，不能 extend（会重复累计）
        if outputs:
            out_ids = list(seq.completion_token_ids)
        if seq.status == SequenceStatus.FINISHED:
            break
    return out_ids, rt


# 图模式（enforce_eager=False）下 Scatter 算子 tiling 有硬约束：
#   updates.shape[0](=kvcache_block_size=256) 必须 < data.shape[0](=num_kvcache_blocks)
# 即图模式池子必须 > 256 块；eager 模式无此约束。用 env 覆盖：
#   ENFORCE_EAGER=0 NUM_KV_BLOCKS=300 python3 test_sparse.py s2
ENFORCE_EAGER = os.getenv("ENFORCE_EAGER", "1") == "1"
NUM_KV_BLOCKS = int(os.getenv("NUM_KV_BLOCKS", "80" if ENFORCE_EAGER else "300"))


def _make_llm(offload: bool, port_delta: int = 0, window_blocks: int = 0,
              num_blocks: int | None = None):
    from nanovllm import LLM
    return LLM(MODEL_PATH,
               enforce_eager=ENFORCE_EAGER,
               num_kvcache_blocks=num_blocks or NUM_KV_BLOCKS,
               max_model_len=16384,
               skip_warmup=True,
               # 图模式下前一实例的 TCPStore 端口可能不被 exit() 及时释放，
               # 同进程第二实例须错开端口（port_delta）
               hccl_port=int(os.getenv("HCCL_PORT", "28000")) + port_delta,
               kv_offload_enable=offload,
               kv_offload_backend=BACKEND,
               kv_offload_capacity_blocks=64,
               kv_offload_ssd_spec="nds:0+0x40000000",
               kv_sparse_window_blocks=window_blocks)


def _greedy():
    from nanovllm import SamplingParams
    return SamplingParams(temperature=0.0, max_tokens=32)


# ============================================================
# S2：端到端逐字一致（基线 vs 下沉+每步 gather-all）
# ============================================================
def test_s2():
    llm0 = _make_llm(offload=False)
    ids_ref, _ = _run_sparse(llm0, PROMPT, _greedy(), gather_per_step=False)
    llm0.exit()

    llm1 = _make_llm(offload=True, port_delta=1)   # 与 llm0 错开 TCPStore 端口
    ids_got, rt = _run_sparse(llm1, PROMPT, _greedy(), gather_per_step=True)
    st = dict(rt.stats)
    llm1.exit()

    assert st["offload_seq"] == 1 and st["gather"] > 0, st
    assert st["gather_blocks"] > 0, st
    assert ids_got == ids_ref, \
        f"输出不一致！\nref={ids_ref[:16]}...\ngot={ids_got[:16]}..."
    print(f"[S2 PASS] 下沉+每步 gather-all，输出逐字一致（{len(ids_got)} tokens）; "
          f"stats={st}")


# ============================================================
# S3：性能报告（gather 延迟 vs topk）
# ============================================================
def test_s3():
    from nanovllm.engine.sparse_retriever import SparseRetriever
    from nanovllm.engine.sequence import SequenceStatus

    llm = _make_llm(offload=True)
    bm = llm.scheduler.block_manager
    rt = SparseRetriever(llm.offloader)
    llm.add_request(PROMPT, _greedy())
    seq = llm.scheduler.waiting[-1]
    # 跑到 prefill 完成
    for _ in range(8):
        llm.step()
        if seq.status == SequenceStatus.RUNNING:
            break
    assert seq.status == SequenceStatus.RUNNING, "prefill 未完成"
    rt.offload_seq(seq, bm)
    n_blocks = sum(1 for h, _ in rt.seq_hashes[id(seq)] if h != -1)
    print(f"序列整块数: {n_blocks}")

    print(f"{'topk':>6} {'块数':>4} {'均时延(ms)':>10} {'块均(ms)':>8}")
    for topk in [4, 8, 16, 32, n_blocks]:
        idxs = list(range(n_blocks))[-topk:]
        ts = []
        for _ in range(3):
            _, ms = rt.gather(seq, bm, idxs)
            ts.append(ms)
        avg = sum(ts) / len(ts)
        print(f"{topk:>6} {len(idxs):>4} {avg:>10.2f} {avg / len(idxs):>8.2f}")
    llm.exit()
    print("[S3 DONE] 性能数据采集完成（backend=%s）" % BACKEND)


# ============================================================
# S4（Phase D / D-T0）：gather-and-remap 机制验证
# 选中块取回 staging 窗口 + block_table 重映射，selector=all 时必须逐字一致
# ============================================================
WINDOW_BLOCKS = int(os.getenv("WINDOW_BLOCKS", "64"))


def _run_remap(llm, prompt, sp, rt, max_steps=64):
    from nanovllm.engine.sequence import SequenceStatus
    bm = llm.scheduler.block_manager
    llm.add_request(prompt, sp)
    seq = llm.scheduler.waiting[-1]
    offloaded = False
    out_ids = []
    for _ in range(max_steps):
        remapped = False
        if rt and offloaded and seq.status == SequenceStatus.RUNNING:
            rt.gather_remap(seq)          # step 前：取回窗口 + remap
            remapped = True
        outputs, _ = llm.step()
        if remapped:
            rt.unmap(seq)                 # step 后：还原表 + 回收窗口（防释放污染）
        if rt and seq.status == SequenceStatus.RUNNING and not offloaded:
            rt.offload_seq(seq, bm)
            offloaded = True
        if outputs:
            out_ids = list(seq.completion_token_ids)
        if seq.status == SequenceStatus.FINISHED:
            break
    return out_ids


def test_s4():
    from nanovllm.engine.sparse_retriever import SparseRetriever

    # 基线
    llm0 = _make_llm(offload=False)
    ids_ref = _run_sparse(llm0, PROMPT, _greedy(), gather_per_step=False)[0]
    llm0.exit()

    # remap 组：窗口保留 WINDOW_BLOCKS 块（kv_cache 尾部），dummy = bm.num_blocks
    # 池容量要求：≥ 序列块数(34+余量) + 窗口(64) → eager 默认 128；图模式 300 天然满足
    llm1 = _make_llm(offload=True, port_delta=1, window_blocks=WINDOW_BLOCKS,
                     num_blocks=max(NUM_KV_BLOCKS, 128))
    bm = llm1.scheduler.block_manager
    rt = SparseRetriever(llm1.offloader, topk_blocks=0, selector="all",
                         window_ids=list(bm.window_block_ids),
                         dummy_id=bm.num_blocks)
    assert len(bm.window_block_ids) == WINDOW_BLOCKS, bm.window_block_ids
    ids_got = _run_remap(llm1, PROMPT, _greedy(), rt)
    st = dict(rt.stats)
    llm1.exit()

    assert st["offload_seq"] == 1 and st["gather"] > 0, st
    assert ids_got == ids_ref, \
        f"remap 输出不一致！\nref={ids_ref[:16]}...\ngot={ids_got[:16]}..."
    print(f"[S4 PASS] gather-and-remap（selector=all），输出逐字一致（{len(ids_got)} tokens）; "
          f"window={WINDOW_BLOCKS} blocks; stats={st}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("s1", "all"):
        test_s1()
    if which in ("s2", "all"):
        test_s2()
    if which in ("s3", "all"):
        test_s3()
    if which in ("s4", "all"):
        test_s4()
    print("== 指定测试全部通过 ==")
