import os
from dataclasses import dataclass
from enum import Enum

from transformers import AutoConfig


class GraphMode(Enum):
    EAGER = "eager"
    MAX_AUTOTUNE = "max-autotune"  # Ascend IR 图模式
    REDUCE_OVERHEAD = "reduce-overhead"  # aclgraph 模式


@dataclass
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 256
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = True
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    use_graph_cache: bool = False
    hccl_port: int = 28000
    graph_mode: str = GraphMode.MAX_AUTOTUNE.value
    is_multimodal: bool = False
    device = "npu"
    trust_remote_code: bool = False
    skip_warmup: bool = False
    # UMM KV offload（Phase A: backend="host" 用 host 内存模拟；
    #                  Phase B: backend="nds" 走 UMM/NPU2SSD 真 SSD）
    kv_offload_enable: bool = False
    kv_offload_backend: str = "host"                  # "host" | "nds"
    kv_offload_capacity_blocks: int = 128             # offload tier 容量（块数）
    kv_offload_ssd_spec: str = "nds:0+0x40000000"     # Phase B 用
    # Phase D：gather-and-remap staging 窗口（kv_cache 尾部保留块数，0=关闭）。
    # 窗口块从 BlockManager 空闲池剔除，专供稀疏取回落位 + block_table 重映射。
    kv_sparse_window_blocks: int = 0

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 16 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=self.trust_remote_code)
        #self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        # Multimodal models (e.g. Qwen3-VL) store the text settings in
        # hf_config.text_config.
        text_config = getattr(self.hf_config, "text_config", self.hf_config)

        max_position_embeddings = getattr(
            text_config,
            "max_position_embeddings",
            None,
        )
        if max_position_embeddings is not None:
            self.max_model_len = min(
                self.max_model_len,
                max_position_embeddings,
            )

        # eos may be defined within the text config
        eos_token_id = getattr(text_config, "eos_token_id", None)
        if eos_token_id is not None:
            self.eos = eos_token_id

        assert self.max_num_batched_tokens >= self.max_model_len

    def __repr__(self):
        attrs = {k: v for k, v in self.__dict__.items() if k != 'hf_config'}
        attrs['hf_config'] = f"{self.hf_config.__class__.__name__}(...)"
        items = [f"{k}={v}" for k, v in attrs.items()]
        return f"Config({', '.join(items)})"
