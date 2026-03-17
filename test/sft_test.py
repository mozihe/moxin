import torch

from test.base_chat import BaseChatCLI


class SFTChatCLI(BaseChatCLI):

    def get_checkpoint_name(self):
        return "sft02.pth"

    def __init__(self):
        super().__init__()
        self.messages = []

    def add_arguments(self, parser):
        parser.add_argument('--history_cnt', default=0, type=int)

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
    SFTChatCLI().chat()


if __name__ == "__main__":
    main()
