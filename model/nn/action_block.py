from torch import nn
from model.nn.action_attention import SelfAttention, CrossAttention
from model.nn.rms_normal import RMSNorm


class ActionExpertLayer(nn.Module):
    def __init__(self, dim, n_heads, dropout=0.0, norm_eps=1e-5):
        super().__init__()
        self.self_attn = SelfAttention(dim, n_heads, dropout)
        self.cross_attn = CrossAttention(dim, n_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim, bias=False),
            nn.SiLU(),
            nn.Linear(4 * dim, dim, bias=False),
        )
        self.norm_sa = RMSNorm(dim, eps=norm_eps)
        self.norm_ca = RMSNorm(dim, eps=norm_eps)
        self.norm_ctx = RMSNorm(dim, eps=norm_eps)
        self.norm_ff = RMSNorm(dim, eps=norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context, context_mask=None, sa_mask=None):
        x = x + self.self_attn(self.norm_sa(x), attn_mask=sa_mask)
        x = x + self.cross_attn(self.norm_ca(x), self.norm_ctx(context), attn_mask=context_mask)
        x = x + self.dropout(self.ffn(self.norm_ff(x)))
        return x
