import torch

from test.base_vlm_chat import BaseVLMChatCLI


class VLMSFTChatCLI(BaseVLMChatCLI):

    def get_checkpoint_name(self):
        return "sft_vlm.pth"

    def prepare_inputs(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        new_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = self.tokenizer(new_prompt)['input_ids'][-self.config.max_seq_len + 1:]
        return torch.tensor(input_ids, device=self.device).unsqueeze(0)

    def on_stream_start(self):
        print('bot: ', end='')


def main():
    VLMSFTChatCLI().chat()


if __name__ == "__main__":
    main()
