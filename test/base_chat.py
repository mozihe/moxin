import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from config.moxin_config import MoXinConfig
from model.moxin_model import MoXinModel


class BaseChatCLI:
    description = "Chat with MoXin"

    def __init__(self):
        self.parser = argparse.ArgumentParser(description=self.description)
        self._add_common_args(self.parser)
        self.add_arguments(self.parser)
        self.args = self.parser.parse_args()
        self.device = torch.device(self.args.device)
        self.config = MoXinConfig()
        self.tokenizer = AutoTokenizer.from_pretrained('tokenizer/moxin_tokenizer')
        self.model = self._load_model().eval().to(self.device)

    def _add_common_args(self, parser):
        parser.add_argument('--out_dir', default='out', type=str)
        parser.add_argument('--temperature', default=0.85, type=float)
        parser.add_argument('--top_p', default=0.85, type=float)
        parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)

    def add_arguments(self, parser):
        pass

    def get_checkpoint_name(self):
        raise NotImplementedError

    def get_checkpoint_path(self):
        return Path(self.args.out_dir) / self.get_checkpoint_name()

    def _load_model(self):
        checkpoint = self.get_checkpoint_path()
        state_dict = torch.load(checkpoint, map_location=self.device)
        model = MoXinModel(self.config)
        filtered_state = {k: v for k, v in state_dict.items() if 'mask' not in k}
        model.load_state_dict(filtered_state, strict=True)
        return model

    def prepare_inputs(self, prompt):
        raise NotImplementedError

    def on_stream_start(self):
        pass

    def on_stream_chunk(self, chunk):
        if chunk:
            print(chunk, end='', flush=True)

    def on_stream_end(self):
        print('\n')

    def post_response(self, answer):
        pass

    def stream_generate(self, inputs):
        outputs = self.model.generate(
            inputs,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=self.config.max_seq_len,
            temperature=self.args.temperature,
            top_p=self.args.top_p,
            stream=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        answer = None
        history_idx = 0
        self.on_stream_start()
        for y in outputs:
            answer = self.tokenizer.decode(y[0].tolist(), skip_special_tokens=True)
            chunk = answer[history_idx:]
            self.on_stream_chunk(chunk)
            history_idx = len(answer)
        self.on_stream_end()
        return answer or ''

    def chat(self):
        for prompt in iter(lambda: input('user: '), ''):
            inputs = self.prepare_inputs(prompt)
            answer = self.stream_generate(inputs)
            self.post_response(answer)
