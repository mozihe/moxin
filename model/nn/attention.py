import torch
from torch import nn
import torch.nn.functional as F
from config.moxin_config import MoXinConfig
from model.utils import rotary_emb, repeat_kv


class Attention(nn.Module):
    def __init__(self, config: MoXinConfig):
        super().__init__()
        self.num_kv_heads = config.n_kv_heads
        self.num_q_heads = config.n_q_heads
        assert self.num_q_heads % self.num_kv_heads == 0

        self.num_head_repeats = self.num_q_heads // self.num_kv_heads
        self.head_dim = config.dim // config.n_q_heads

        self.qkv_proj = nn.Linear(
            config.dim,
            (self.num_q_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=False
        )
        self.out_proj = nn.Linear(
            self.num_q_heads * self.head_dim, config.dim, bias=False
        )

        self.dropout = nn.Dropout(config.dropout)
        self.dropout_p = config.dropout

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        B, T, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)

        q, k, v = torch.split(
            qkv,
            [
                self.num_q_heads * self.head_dim,
                self.num_kv_heads * self.head_dim,
                self.num_kv_heads * self.head_dim,
            ],
            dim=-1,
        )

        q = q.view(B, T, self.num_q_heads, self.head_dim)
        k = k.view(B, T, self.num_kv_heads, self.head_dim)
        v = v.view(B, T, self.num_kv_heads, self.head_dim)

        q, k = rotary_emb(q, k, rotary_pos_emb)

        if past_key_value is not None:
            prev_k, prev_v = past_key_value
            k = torch.cat([prev_k, k], dim=1)
            v = torch.cat([prev_v, v], dim=1)

        cache = (k, v)

        k = repeat_kv(k, self.num_head_repeats)
        v = repeat_kv(v, self.num_head_repeats)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn_p = self.dropout_p if self.training else 0.0

        if past_key_value is None:
            attn_mask, is_causal = None, True
        elif T == 1:
            attn_mask, is_causal = None, False
        else:
            q_len, kv_len = q.size(-2), k.size(-2)
            past_len = kv_len - q_len
            i = torch.arange(q_len, device=q.device).unsqueeze(1)
            j = torch.arange(kv_len, device=q.device).unsqueeze(0)
            causal_mask = j <= (past_len + i)

            attn_mask = torch.zeros((1, 1, q_len, kv_len), device=q.device, dtype=q.dtype)
            attn_mask.masked_fill_(~causal_mask, float("-inf"))
            is_causal = False

        attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=attn_p, is_causal=is_causal)

        attn_output = (attn_output.transpose(1, 2).contiguous().view(B, T, -1))
        output = self.dropout(self.out_proj(attn_output))
        return output, cache
