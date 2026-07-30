import torch
from torch import nn


class Sampler(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        real_bs = temperatures.shape[0]
        if logits.shape[0] != real_bs:
            logits = logits[:real_bs, :]
        greedy_mask = temperatures <= 1e-10
        logits = logits.float() / temperatures.clamp(min=1e-5).unsqueeze(-1)
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
        if greedy_mask.any():
            # temperature=0 → 贪心 argmax（确定性输出，供正确性对比测试使用）
            sampled = torch.where(greedy_mask, logits.argmax(dim=-1), sampled)
        return sampled
