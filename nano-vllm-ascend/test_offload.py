# SPDX-License-Identifier: Apache-2.0
"""UMM KV offload Phase A 验收脚本（host 后端）。

用法（容器内，仓库根目录）：
    python3 test_offload.py t3          # 单元级：spill/restore 数据逐字节（无需模型）
    python3 test_offload.py t1t2        # 端到端：共享前缀 + 淘汰 + 命中 + 输出一致
    python3 test_offload.py all         # 先 t3 后 t1t2

T3 不加载模型，秒级完成；T1/T2 需要 Qwen3-0.6B 权重（修改下方 MODEL_PATH）。
"""
import os
import sys
import types

import torch

MODEL_PATH = "/root/vllmworkspace/models/Qwen3-0.6B"


# ============================================================
# T3：单元级数据正确性（BlockManager + KvOffloader，小尺寸假 KV cache）
# ============================================================
def test_t3():
    from nanovllm.engine.block_manager import BlockManager
    from nanovllm.engine.sequence import Sequence
    from nanovllm.engine.kv_offloader import KvOffloader

    BS, NBLK, L, HD = 4, 8, 2, 2          # block_size=4, 8 块, 2 层, 维度 2
    cfg = types.SimpleNamespace(
        kv_offload_backend="host",
        kv_offload_capacity_blocks=16,
        kv_offload_ssd_spec="",
    )
    off = KvOffloader(cfg)
    # CPU 假 kv_cache（真机为 NPU 大张量，布局相同：(2, L, N, BS, HD)）
    kv = torch.zeros(2, L, NBLK, BS, HD, dtype=torch.float32)
    off.bind_kv_cache(kv)

    bm = BlockManager(NBLK, BS)
    bm.offloader = off

    # ---- 1) 序列 A（8 token = 2 整块）分配并写入已知 pattern ----
    tokensA = [10, 11, 12, 13, 14, 15, 16, 17]
    seqA = Sequence(tokensA, block_size=BS)
    assert bm.can_allocate(seqA)
    bm.allocate(seqA)
    b0, b1 = seqA.block_table
    kv[:, :, b0] = 1.0
    kv[:, :, b1] = 2.0
    snap0 = kv[:, :, b0].clone()
    snap1 = kv[:, :, b1].clone()
    bm.deallocate(seqA)                    # A 结束，块回 free（尸体块，内容仍在）

    # ---- 2) 灌入其他序列，迫使 A 的块被复用 → 触发钩子A spill ----
    fillers = []
    tok = 100
    while off.stats["spill"] < 2 and tok < 100 + BS * 40:
        s = Sequence(list(range(tok, tok + BS)), block_size=BS)
        tok += BS
        bm.allocate(s)
        fillers.append(s)
    assert off.stats["spill"] == 2, f"应 spill 2 块，实际 {off.stats['spill']}"

    # ---- 3) 覆写原块（模拟新数据污染），证明 restore 靠的是 offload tier ----
    kv[:, :, b0] = -99.0
    kv[:, :, b1] = -99.0

    # ---- 4) 释放 filler（腾空闲块），同前缀序列 B 到来 → 钩子B restore ----
    for s in fillers:
        bm.deallocate(s)
    seqB = Sequence(list(tokensA), block_size=BS)
    assert bm.can_allocate(seqB)
    bm.allocate(seqB)
    assert off.stats["restore"] == 2, f"应 restore 2 块，实际 {off.stats['restore']}"
    nb0, nb1 = seqB.block_table

    # T3 主断言：逐字节一致
    assert torch.equal(kv[:, :, nb0], snap0), "块0 数据不一致"
    assert torch.equal(kv[:, :, nb1], snap1), "块1 数据不一致"

    # 语义断言：命中被计为 cached tokens；引用计数归一
    assert seqB.num_cached_tokens == 2 * BS, f"num_cached_tokens={seqB.num_cached_tokens}"
    assert bm.blocks[nb0].ref_count == 1 and bm.blocks[nb1].ref_count == 1
    # contains 双校验：相同 hash 不同 token 不应命中
    hA0 = BlockManager.compute_hash(tokensA[:BS])
    assert not off.contains(hA0, [999] * BS)

    # 清理引用，防止影响统计
    bm.deallocate(seqB)
    print(f"[T3 PASS] spill={off.stats['spill']} restore={off.stats['restore']} "
          f"evict={off.stats['evict']}，KV 逐字节一致")


# ============================================================
# T1/T2：端到端（真实模型，共享前缀 + 淘汰 + 命中 + 输出一致）
# ============================================================
def _gen(llm, prompts, max_tokens=32):
    from nanovllm import SamplingParams
    sp = [SamplingParams(temperature=0.0, max_tokens=max_tokens)] * len(prompts)
    return llm.generate(prompts, sp, use_tqdm=False)


def test_t1t2():
    from nanovllm import LLM

    PREFIX_LEN = 600                       # > 2 个 block（block_size=256）
    N_FILL = 48                            # 无关长请求数，制造淘汰压力（总需求 ≫ 64 块）

    # 注意：图模式（enforce_eager=False）下 Scatter tiling 要求 num_kvcache_blocks > kvcache_block_size(256)，
    # 小池淘汰实验只能在 eager 模式做；图模式用 NUM_KV_BLOCKS env 调大（≥300）。
    _eager = os.getenv("ENFORCE_EAGER", "1") == "1"
    common = dict(
        enforce_eager=_eager,
        num_kvcache_blocks=int(os.getenv("NUM_KV_BLOCKS", "65" if _eager else "300")),
        max_model_len=2048,
        skip_warmup=True,
        hccl_port=int(os.getenv("HCCL_PORT", "28000")),
    )

    # 固定前缀：用重复但确定性的文本（~600+ token）
    prefix = ("人工智能的发展历史可以追溯到二十世纪五十年代。"
              "从图灵测试到达特茅斯会议，从专家系统到深度学习，") * 40
    qA = prefix + " 请用一句话总结上文。"
    qB = prefix + " 请列举上文提到的三个关键节点。"
    fillers = [f"请详细论述主题{i}的历史与现状，" + "展开" * 500 for i in range(N_FILL)]

    # ---- 对照组：offload 关闭 ----
    llm0 = LLM(MODEL_PATH, kv_offload_enable=False, **common)
    outB_ref = _gen(llm0, [qB])[0]["token_ids"]
    llm0.exit()   # del 不触发清理：dist 进程组需显式销毁

    # ---- 实验组：offload 开启 ----
    # 图模式下 llm0 的 TCPStore 端口可能未随 exit() 及时释放，第二实例错开端口
    common1 = dict(common)
    common1["hccl_port"] = common["hccl_port"] + 1
    llm1 = LLM(MODEL_PATH, kv_offload_enable=True,
               kv_offload_backend="host",
               kv_offload_capacity_blocks=64, **common1)
    _gen(llm1, [qA])                       # 阶段1：建立前缀缓存
    _gen(llm1, fillers, max_tokens=1)      # 阶段2：灌入无关请求挤出前缀块
    st1 = dict(llm1.offloader.stats)
    outB = _gen(llm1, [qB])[0]["token_ids"]
    st2 = dict(llm1.offloader.stats)

    # T1：spill 与 restore 都真实发生
    assert st1["spill"] > 0, f"未发生 spill：{st1}（淘汰压力不足，加大 N_FILL 或调低显存）"
    assert st2["restore"] > st1["restore"], f"未发生 restore：{st1} -> {st2}"
    print(f"[T1 PASS] stats after fill={st1}, after queryB={st2}")

    # T2：输出与对照组逐字一致（temperature=0）
    assert outB == outB_ref, \
        f"输出不一致！\nref : {outB_ref[:32]}...\ngot : {outB[:32]}..."
    print(f"[T2 PASS] 输出逐字一致（{len(outB)} tokens）")
    llm1.exit()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("t3", "all"):
        test_t3()
    if which in ("t1t2", "all"):
        test_t1t2()
    print("== 指定测试全部通过 ==")
