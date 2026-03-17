import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from config.moxin_config import MoXinConfig
from model.nn.moe_block import MOEBlock
from model.nn.rms_normal import RMSNorm
from model.utils import get_rope_angles
from model.nn.block import Block


class MoXinModel(PreTrainedModel):
    config_class = MoXinConfig

    def __init__(self, args: MoXinConfig = None):
        self.config = args or MoXinConfig()
        super().__init__(self.config)
        self.vocab_size, self.n_ff_layers, self.n_moe_layers = self.config.vocab_size, self.config.n_ff_layers, self.config.n_moe_layers
        self.input = nn.Embedding(self.config.vocab_size, self.config.dim)
        self.dropout = nn.Dropout(self.config.dropout)
        self.layers = nn.ModuleList([Block(i, self.config) for i in range(self.n_ff_layers)] + [MOEBlock(i + self.n_ff_layers, self.config) for i in range(self.n_moe_layers)])
        self.norm = RMSNorm(self.config.dim, eps=self.config.norm_eps)
        self.output = nn.Linear(self.config.dim, self.config.vocab_size, bias=False)
        self.input.weight = self.output.weight
        self.register_buffer("pos_cis", get_rope_angles(dim=self.config.dim // self.config.n_q_heads, base=self.config.rope_theta), persistent=False)

    def forward(self, input_ids: [torch.Tensor] = None, past_key_values: [[torch.Tensor, torch.Tensor]] = None, logits_to_keep: [int, torch.Tensor] = 0, **args):
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = args.get('start_pos', 0)
        h = self.input(input_ids)
        if self.training:
            h = self.dropout(h)
        pos_cis = self.pos_cis[start_pos:start_pos + input_ids.size(1)]
        past_kvs = []
        aux_loss = h.new_zeros(())
        for l, layer in enumerate(self.layers):
            if isinstance(layer, MOEBlock):
                h, past_kv, al = layer(h, pos_cis, past_key_value=past_key_values[l])
                aux_loss += al
            else:
                h, past_kv = layer(h, pos_cis, past_key_value=past_key_values[l])
            past_kvs.append(past_kv)
        slice_indices = logits_to_keep if not isinstance(logits_to_keep, int) else (slice(None) if logits_to_keep == 0 else slice(-logits_to_keep, None))
        logits = self.output(self.norm(h)[:, slice_indices, :])
        return logits, past_kvs, aux_loss

    @torch.inference_mode()
    def generate(self, input_ids, eos_token_id=2, max_new_tokens=1024, temperature=0.75, top_p=0.90, stream=False, rp=1., pad_token_id=0, num_return_sequences=1, **kwargs):
        if stream:
            return self.stream(input_ids, eos_token_id, max_new_tokens, temperature, top_p, rp, **kwargs)
        was_training = self.training
        if was_training:
            self.eval()
        try:
            generated = []
            B = input_ids.size(0)
            for i in range(B):
                non_pad = input_ids[i][input_ids[i] != pad_token_id].unsqueeze(0)
                for _ in range(num_return_sequences):
                    step_chunks = self.stream(non_pad, eos_token_id, max_new_tokens, temperature, top_p, rp, **kwargs)
                    toks = [chunk[:, -1:] for chunk in step_chunks]
                    gen = torch.cat(toks, dim=-1) if len(toks) > 0 else non_pad.new_empty(1, 0)
                    full_seq = torch.cat([non_pad, gen], dim=-1)
                    generated.append(full_seq)
            max_len = max(seq.size(1) for seq in generated)
            padded = [torch.cat([seq, torch.full((1, max_len - seq.size(1)), pad_token_id, dtype=seq.dtype, device=seq.device)],dim=-1) for seq in generated]
            out = torch.cat(padded, dim=0)
            return out.view(B * num_return_sequences, -1)
        finally:
            if was_training:
                self.train()

    def _apply_repetition_penalty(self, logits: torch.Tensor, prev_tokens: torch.Tensor, rp: float):
        if rp == 1.0:
            return logits
        prev_tokens = torch.unique(prev_tokens, sorted=False)
        if prev_tokens.numel() == 0:
            return logits
        picked = logits.index_select(dim=1, index=prev_tokens)
        penalized = torch.where(picked > 0, picked / rp, picked * rp)
        logits.scatter_(1, prev_tokens.unsqueeze(0), penalized)
        return logits

    def stream(self, input_ids, eos_token_id, max_new_tokens, temperature, top_p, rp, **kwargs):
        was_training = self.training
        if was_training:
            self.eval()
        try:
            with torch.inference_mode():
                start_len = input_ids.shape[1]
                generated_len = 0
                first_step = True
                past_kvs = None
                while generated_len < max_new_tokens:
                    if first_step:
                        logits, past_kvs, _ = self(input_ids, past_key_values=past_kvs, **kwargs)
                        first_step = False
                    else:
                        logits, past_kvs, _ = self(input_ids[:, -1:], past_key_values=past_kvs, start_pos=start_len + generated_len - 1, **kwargs)
                    logits = logits[:, -1, :]
                    logits = self._apply_repetition_penalty(logits, input_ids[0], rp)
                    logits = logits / (temperature + 1e-9)
                    if top_p is not None and top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                        probs = F.softmax(sorted_logits, dim=-1)
                        cumprobs = torch.cumsum(probs, dim=-1)
                        to_remove = cumprobs > top_p
                        to_remove[:, 1:] = to_remove[:, :-1].clone()
                        to_remove[:, 0] = False
                        indices_to_remove = to_remove.scatter(1, sorted_indices, to_remove)
                        logits[indices_to_remove] = -float('inf')
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    input_ids = torch.cat((input_ids, next_token), dim=1)
                    generated_len += 1
                    yield input_ids[:, start_len:]
                    if next_token.item() == eos_token_id:
                        break
        finally:
            if was_training:
                self.train()