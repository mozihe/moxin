from torch import nn
from config.moxin_config import MoXinConfig
from model.nn.attention import Attention
from model.nn.feed_forward import FeedForward
from model.nn.rms_normal import RMSNorm


class Block(nn.Module):
    def __init__(self, layer_id: int, args: MoXinConfig):
        super().__init__()
        self.attention = Attention(args)
        self.layer_id = layer_id
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.feed_forward = FeedForward(args)

    def forward(self, x, pos_cis, past_key_value=None):
        attention_output, past_kv = self.attention(self.attention_norm(x), pos_cis, past_key_value=past_key_value)
        h = x + attention_output
        out = h + self.feed_forward(self.ffn_norm(h))
        return out, past_kv