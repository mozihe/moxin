import math
import torch
from torch import nn
from model.nn.action_block import ActionExpertLayer
from model.nn.rms_normal import RMSNorm


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = math.log(10000) / (half - 1)
        freq = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -freq)
        emb = t[:, None].float() * freq[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1).to(t.dtype)


class ActionExpert(nn.Module):
    def __init__(self, dim, action_dim=7, proprio_dim=7, chunk_size=16,
                 n_layers=2, n_heads=8, dropout=0.0, norm_eps=1e-5):
        super().__init__()
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim),
        )
        self.proprio_enc = nn.Sequential(
            nn.Linear(proprio_dim, dim), nn.SiLU(), nn.Linear(dim, dim),
        )
        self.action_in = nn.Linear(action_dim, dim)
        self.action_out = nn.Linear(dim, action_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, chunk_size + 1, dim) * 0.02)

        self.layers = nn.ModuleList([
            ActionExpertLayer(dim, n_heads, dropout, norm_eps)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim, eps=norm_eps)

    def forward(self, vlm_features, proprio, noisy_actions, timestep,
                context_mask=None, action_mask=None):
        t_emb = self.time_emb(timestep)
        p_emb = self.proprio_enc(proprio)
        a_emb = self.action_in(noisy_actions) + t_emb.unsqueeze(1)

        tokens = torch.cat([p_emb.unsqueeze(1), a_emb], dim=1)
        tokens = tokens + self.pos_emb[:, :tokens.shape[1], :]

        if context_mask is not None:
            context_mask = context_mask[:, None, None, :]

        sa_mask = None
        if action_mask is not None:
            B = action_mask.shape[0]
            proprio_valid = action_mask.new_ones(B, 1)
            valid = torch.cat([proprio_valid, action_mask], dim=1).bool()
            sa_mask = (valid.unsqueeze(1) & valid.unsqueeze(2)).unsqueeze(1)

        for layer in self.layers:
            tokens = layer(tokens, vlm_features, context_mask=context_mask, sa_mask=sa_mask)

        tokens = self.norm(tokens)
        return self.action_out(tokens[:, 1:, :])
