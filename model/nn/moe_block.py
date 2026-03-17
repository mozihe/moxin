from torch import nn
from config.moxin_config import MoXinConfig
from model.nn.attention import Attention
from model.nn.moe_feed_forward import MOEFeedForward
from model.nn.rms_normal import RMSNorm


class MOEBlock(nn.Module):
    def __init__(self, layer_id: int, args: MoXinConfig):
        super().__init__()
        self.attention = Attention(args)
        self.layer_id = layer_id
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.feed_forward =  MOEFeedForward(args)

    def forward(self, x, pos_cis, past_key_value=None):
        attention_output, past_kv = self.attention(self.attention_norm(x), pos_cis, past_key_value=past_key_value)
        h = x + attention_output
        feed_forward_output, aux_loss = self.feed_forward(self.ffn_norm(h))
        out = h + feed_forward_output
        return out, past_kv, aux_loss