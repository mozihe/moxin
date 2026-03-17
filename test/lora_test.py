import torch
from test.base_chat import BaseChatCLI

from model.moxin_model import MoXinModel
from model.lora import LoRAInjector, find_linear_targets

import os

class LoRAChatCLI(BaseChatCLI):
    description = "Chat with MoXin + LoRA"

    def add_arguments(self, parser):
        parser.add_argument('--base_ckpt_name', default='sft02.pth', type=str)

        parser.add_argument('--history_cnt', default=0, type=int)

        parser.add_argument('--lora_path', default='out/moxin-lora.pt', type=str)
        parser.add_argument('--lora_rank', default=16, type=int)
        parser.add_argument('--lora_alpha', default=16, type=int)
        parser.add_argument('--lora_dropout', default=0.0, type=float)
        parser.add_argument('--lora_patterns', nargs='*', default=None)
        parser.add_argument('--merge', action='store_true', default=False)

    def get_checkpoint_name(self):
        return self.args.base_ckpt_name

    def _load_model(self):
        checkpoint = self.get_checkpoint_path()
        state_dict = torch.load(checkpoint, map_location='cpu')
        model = MoXinModel(self.config)
        filtered_state = {k: v for k, v in state_dict.items() if 'mask' not in k}
        model.load_state_dict(filtered_state, strict=False)
        model.to(self.device)

        self.injector = LoRAInjector(model)
        targets = find_linear_targets(model, self.args.lora_patterns)
        self.injector.attach(
            targets,
            rank=self.args.lora_rank,
            alpha=self.args.lora_alpha,
            dropout=self.args.lora_dropout,
            fan_in_fan_out=False,
        )

        if self.args.lora_path and os.path.isfile(self.args.lora_path):
            lora_sd = torch.load(self.args.lora_path, map_location='cpu')
            self.injector.load_lora_state_dict(lora_sd, strict=False)
        else:
            print(f"LoRA weights not found: {self.args.lora_path}")

        if self.args.merge:
            self.injector.merge_all()

        return model

    def __init__(self):
        super().__init__()
        self.messages = []

    def prepare_inputs(self, prompt):
        history_cnt = self.args.history_cnt
        if history_cnt:
            self.messages = self.messages[-history_cnt:]
        else:
            self.messages = []
        self.messages.append({"role": "user", "content": prompt})
        new_prompt = self.tokenizer.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)[-self.config.max_seq_len - 1:]
        input_ids = self.tokenizer(new_prompt)['input_ids']
        return torch.tensor(input_ids, device=self.device).unsqueeze(0)

    def on_stream_start(self):
        print('bot: ', end='')

    def post_response(self, answer):
        if answer:
            self.messages.append({"role": "assistant", "content": answer})


def main():
    LoRAChatCLI().chat()


if __name__ == "__main__":
    main()
