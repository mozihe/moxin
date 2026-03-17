import json
import io
from PIL import Image
from torch.utils.data import Dataset
import torch
import pyarrow.parquet as pq
from model.moxin_vlm_model import MoXinVLM


class VLMDataset(Dataset):
    def __init__(self, parquet_path, tokenizer, preprocess=None, max_length=512,
                 image_special_token='@' * 196):
        super().__init__()
        self.table = pq.read_table(parquet_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocess = preprocess
        self.image_token = image_special_token
        self.bos_ids = tokenizer('<|assistant|>', add_special_tokens=False).input_ids
        self.eos_ids = tokenizer('<|end|>', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.table)

    def _create_chat_prompt(self, conversations):
        messages = []
        for i, turn in enumerate(conversations):
            role = turn["role"]
            messages.append({"role": role, "content": turn['content'].replace('<image>', self.image_token)})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    def _generate_loss_mask(self, input_ids):
        loss_mask = [0] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_ids)] == self.bos_ids:
                start = i + len(self.bos_ids)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_ids)] == self.eos_ids:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_ids), len(input_ids))):
                    loss_mask[j] = 1
                i = end + len(self.eos_ids) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask

    def __getitem__(self, index: int):
        conversations = json.loads(self.table['conversations'][index].as_py())
        image_bytes = self.table['image_bytes'][index].as_py()

        prompt = self._create_chat_prompt(conversations)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        loss_mask = self._generate_loss_mask(input_ids)

        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)

        image = Image.open(io.BytesIO(image_bytes))
        image_tensor = MoXinVLM.image2tensor(image, self.preprocess).unsqueeze(0)

        return X, Y, loss_mask, image_tensor
