from config.moxin_config import MoXinConfig
from model.moxin_model import MoXinModel
from model.nn.vision_proj import VisionProj
from model.nn.moe_block import MOEBlock
from model.utils import image2tensor
from typing import Optional, Tuple, List
import warnings
from transformers import CLIPProcessor, CLIPModel, AutoTokenizer
import torch

warnings.filterwarnings('ignore')


class MoXinVLM(MoXinModel):
    config_class = MoXinConfig
    _image_token_id = None

    def __init__(self, params: MoXinConfig = None, image_special_token: str = None, image_ids: List[int] = None):
        super().__init__(params)
        if not params:
            params = MoXinConfig()
        self.params = params
        self.vision_encoder, self.processor = self.__class__.get_vision_model()
        self.vision_proj = VisionProj(lm_dim=params.dim)
        self.image_special_token = image_special_token or '@' * 196
        self.image_ids = image_ids or [self._get_image_token_id()] * 196

    @classmethod
    def _get_image_token_id(cls, tokenizer_path='tokenizer/moxin_tokenizer'):
        if cls._image_token_id is None:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            cls._image_token_id = tokenizer('@', add_special_tokens=False).input_ids[0]
        return cls._image_token_id

    @staticmethod
    def get_vision_model(model_path="./model/clip-vit-base-patch16"):
        model = CLIPModel.from_pretrained(model_path)
        processor = CLIPProcessor.from_pretrained(model_path)
        for param in model.parameters():
            param.requires_grad = False
        return model.eval(), processor

    @staticmethod
    def image2tensor(image, processor):
        return image2tensor(image, processor)

    @staticmethod
    def get_image_embeddings(image_tensors, vision_model):
        with torch.no_grad():
            outputs = vision_model.vision_model(pixel_values=image_tensors)
        return outputs.last_hidden_state[:, 1:, :]

    def count_vision_proj(self, tokens, h, vision_tensors=None, seqlen=512):
        def find_indices(tokens, image_ids):
            image_ids_tensor = torch.tensor(image_ids).to(tokens.device)
            len_image_ids = len(image_ids)
            if len_image_ids > tokens.size(1):
                return None
            tokens_view = tokens.unfold(1, len_image_ids, 1)
            matches = (tokens_view == image_ids_tensor).all(dim=2)
            return {
                batch_idx: [(idx.item(), idx.item() + len_image_ids - 1) for idx in
                            matches[batch_idx].nonzero(as_tuple=True)[0]]
                for batch_idx in range(tokens.size(0)) if matches[batch_idx].any()
            } or None

        image_indices = find_indices(tokens, self.image_ids)
        if vision_tensors is not None and image_indices:
            vision_proj = self.vision_proj(vision_tensors)
            new_h = []
            for i in range(h.size(0)):
                if i in image_indices:
                    h_i = h[i]
                    img_idx = 0
                    for start_idx, end_idx in image_indices[i]:
                        if img_idx < vision_proj.size(1):
                            h_i = torch.cat((h_i[:start_idx], vision_proj[i][img_idx], h_i[end_idx + 1:]), dim=0)[:seqlen]
                            img_idx += 1
                    new_h.append(h_i)
                else:
                    new_h.append(h[i])
            return torch.stack(new_h, dim=0)
        return h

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
            h = self.count_vision_proj(tokens=input_ids, h=h, vision_tensors=vision_tensors, seqlen=input_ids.shape[1])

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

        hidden_states = self.norm(h)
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
        return logits, past_kvs, aux_loss
