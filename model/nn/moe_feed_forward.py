import torch
from torch import nn
from config.moxin_config import MoXinConfig
from model.nn.feed_forward import FeedForward
from model.nn.moe_gate import MoEGate


class MOEFeedForward(nn.Module):
    def __init__(self, args: MoXinConfig):
        super().__init__()
        self.num_experts_per_tok = args.num_experts_per_tok
        self.experts = nn.ModuleList([FeedForward(args) for _ in range(args.num_experts)])
        self.gate = MoEGate(args)
        self.num_shared_experts = args.num_shared_experts
        if self.num_shared_experts > 0:
            self.shared_experts = nn.ModuleList([FeedForward(args) for _ in range(self.num_shared_experts)])
        else:
            self.shared_experts = None

    def forward(self, x):
        bsz, seq_len, dim = x.shape
        x_flat = x.contiguous().view(-1, dim)
        top_idx, top_weight, aux_loss = self.gate(x)
        flat_idx = top_idx.view(-1)
        flat_w = top_weight.view(-1, 1)

        if self.training:
            y_flat = self._route_execute_flat(x_flat=x_flat, flat_expert_indices=flat_idx, flat_expert_weights=flat_w, k=self.num_experts_per_tok)
        else:
            y_flat = self.moe_infer(x_flat, flat_expert_indices=flat_idx, flat_expert_weights=flat_w)

        y = y_flat.view(bsz, seq_len, dim)

        if self.shared_experts is not None:
            y_shared = self._forward_shared(x)
            if self.num_shared_experts > 1:
                y_shared = y_shared / float(self.num_shared_experts)
            y = y + y_shared.to(y.dtype)

        return y, aux_loss

    def _route_execute_flat(self, x_flat, flat_expert_indices, flat_expert_weights, k: int):
        sort_idx = flat_expert_indices.argsort()
        token_idx_sorted = sort_idx // k
        w_sorted = flat_expert_weights[sort_idx]
        exp_sorted = flat_expert_indices[sort_idx]

        counts = exp_sorted.bincount(minlength=len(self.experts))
        cumsum = counts.cumsum(0)

        y_flat = torch.zeros_like(x_flat)

        start = 0
        for e, end in enumerate(cumsum.tolist()):
            if end == start:
                continue
            sl = slice(start, end)
            tok_idx_e = token_idx_sorted[sl]
            x_e = x_flat[tok_idx_e]
            out_e = self.experts[e](x_e)
            out_e = out_e * w_sorted[sl].to(out_e.dtype)
            y_flat.index_add_(0, tok_idx_e, out_e.to(y_flat.dtype))
            start = end
        return y_flat

    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        return self._route_execute_flat(x_flat=x, flat_expert_indices=flat_expert_indices, flat_expert_weights=flat_expert_weights, k=self.num_experts_per_tok)

    def _forward_shared(self, x: torch.Tensor) -> torch.Tensor:
        assert self.shared_experts is not None and self.num_shared_experts > 0
        y = None
        for ff in self.shared_experts:
            out = ff(x)
            y = out if y is None else (y + out)
        return y if y is not None else torch.zeros_like(x)