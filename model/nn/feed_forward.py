import torch.nn as nn
import torch.nn.functional as F
from config.moxin_config import MoXinConfig


class FeedForward(nn.Module):
    def __init__(self, cfg: MoXinConfig):
        super().__init__()
        self.up_gate = nn.Linear(cfg.dim, 2 * cfg.hidden_dim, bias=False)
        self.down = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        up, gate = self.up_gate(x).chunk(2, dim=-1)
        y = F.silu(up) * gate
        return self.dropout(self.down(y))
