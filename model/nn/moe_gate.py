import torch
from torch import nn
import torch.nn.functional as F
from config.moxin_config import MoXinConfig
import math


class MoEGate(nn.Module):
    def __init__(self, args: MoXinConfig):
        super().__init__()
        self.num_experts_per_tok = args.num_experts_per_tok
        self.num_experts = args.num_experts
        self.loss_alpha = args.loss_alpha
        self.weight = nn.Parameter(torch.empty((self.num_experts, args.dim)))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, h)
        logits = F.linear(hidden_states, self.weight, None)
        scores = logits.softmax(dim=-1)
        top_weight, top_idx = torch.topk(scores, k=self.num_experts_per_tok, dim=-1, sorted=False)
        denominator = top_weight.sum(dim=-1, keepdim=True) + 1e-20
        top_weight = top_weight / denominator
        if self.training:
            gate_avg = scores.view(bsz, seq_len, -1).mean(dim=1)
            route_counts = torch.zeros(bsz, self.num_experts, device=scores.device, dtype=scores.dtype)
            chosen_idx = top_idx.view(bsz, -1)
            route_counts.scatter_add_(1, chosen_idx, torch.ones((bsz, seq_len * self.num_experts_per_tok), device=route_counts.device, dtype=route_counts.dtype))
            route_share = route_counts / (seq_len * self.num_experts_per_tok)
            aux_loss = (self.num_experts * (route_share.detach() * gate_avg).sum(dim=1)).mean() * self.loss_alpha
        else:
            aux_loss = torch.tensor(0.0, device=scores.device, dtype=scores.dtype)

        return top_idx, top_weight, aux_loss
