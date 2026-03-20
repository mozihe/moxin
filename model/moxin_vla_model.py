import torch
import torch.nn.functional as F
from typing import Optional, List, Tuple

from config.moxin_config import MoXinConfig
from model.moxin_vlm_model import MoXinVLM
from model.nn.action_expert import ActionExpert
from model.nn.flow_matching import FlowMatching
from model.nn.moe_block import MOEBlock


class MoXinVLA(MoXinVLM):
    config_class = MoXinConfig

    def __init__(self, params: MoXinConfig = None, action_dim=7, proprio_dim=7,
                 action_chunk_size=16, action_expert_layers=3, action_expert_heads=8,
                 flow_matching_steps=10, n_fuse_layers=4,
                 proprio_drop_rate=0.0, cfg_drop_rate=0.05, cfg_guidance_scale=1.5,
                 **kwargs):
        super().__init__(params, **kwargs)
        if not params:
            params = MoXinConfig()
        self.params = params
        self.action_dim = action_dim
        self.action_chunk_size = action_chunk_size
        self.n_fuse_layers = n_fuse_layers

        self.layer_weights = torch.nn.Parameter(torch.zeros(n_fuse_layers))

        self.action_expert = ActionExpert(
            dim=params.dim, action_dim=action_dim, proprio_dim=proprio_dim,
            chunk_size=action_chunk_size, n_layers=action_expert_layers,
            n_heads=action_expert_heads, dropout=params.dropout, norm_eps=params.norm_eps,
        )
        self.flow_matching = FlowMatching(
            inference_steps=flow_matching_steps,
            cfg_drop_rate=cfg_drop_rate, cfg_guidance_scale=cfg_guidance_scale,
            proprio_drop_rate=proprio_drop_rate,
        )

    def _encode(self, input_ids, past_key_values=None, start_pos=0, pixel_tensors=None):
        past_key_values = past_key_values or [None] * len(self.layers)
        h = self.input(input_ids)

        if self.training:
            h = self.dropout(h)

        if pixel_tensors is not None and start_pos == 0:
            if len(pixel_tensors.shape) == 6:
                pixel_tensors = pixel_tensors.squeeze(2)
            bs, num, c, im_h, im_w = pixel_tensors.shape
            vision_tensors = torch.stack([
                MoXinVLM.get_image_embeddings(pixel_tensors[:, i, :, :, :], self.vision_encoder)
                for i in range(num)
            ], dim=1)
            h = self.count_vision_proj(
                tokens=input_ids, h=h, vision_tensors=vision_tensors,
                seqlen=input_ids.shape[1])

        pos_cis = self.pos_cis[start_pos:start_pos + input_ids.size(1)]
        past_kvs = []
        aux_loss = h.new_zeros(())
        fuse_start = len(self.layers) - self.n_fuse_layers
        fuse_outputs = []

        for l, layer in enumerate(self.layers):
            if isinstance(layer, MOEBlock):
                h, past_kv, al = layer(h, pos_cis, past_key_value=past_key_values[l])
                aux_loss += al
            else:
                h, past_kv = layer(h, pos_cis, past_key_value=past_key_values[l])
            past_kvs.append(past_kv)
            if l >= fuse_start:
                fuse_outputs.append(h)

        w = F.softmax(self.layer_weights, dim=0)
        fused = sum(wi * fi for wi, fi in zip(w, fuse_outputs))
        hidden_states = self.norm(fused)
        return hidden_states, past_kvs, aux_loss

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                logits_to_keep: [int, torch.Tensor] = 0,
                **args):
        hidden_states, past_kvs, aux_loss = self._encode(
            input_ids, past_key_values,
            start_pos=args.get('start_pos', 0),
            pixel_tensors=args.get('pixel_tensors', None),
        )

        slice_indices = logits_to_keep if not isinstance(logits_to_keep, int) else (slice(None) if logits_to_keep == 0 else slice(-logits_to_keep, None))
        logits = self.output(hidden_states[:, slice_indices, :])

        action_loss = hidden_states.new_zeros(())
        proprio = args.get('proprio', None)
        actions = args.get('actions', None)
        if proprio is not None and actions is not None:
            action_loss = self.flow_matching.compute_loss(
                self.action_expert, hidden_states, proprio, actions,
                action_mask=args.get('action_mask', None),
                context_mask=args.get('context_mask', None),
            )

        return logits, hidden_states, past_kvs, aux_loss, action_loss

    def generate(self, *args, **kwargs):
        raise NotImplementedError

    def stream(self, *args, **kwargs):
        raise NotImplementedError

    @torch.inference_mode()
    def predict_actions(self, input_ids, pixel_tensors, proprio,
                        num_steps=None, guidance_scale=None):
        hidden_states, _, _ = self._encode(input_ids, pixel_tensors=pixel_tensors)
        return self.flow_matching.sample(
            self.action_expert, hidden_states, proprio,
            chunk_size=self.action_chunk_size,
            action_dim=self.action_dim,
            num_steps=num_steps, guidance_scale=guidance_scale,
        )
