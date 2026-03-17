import torch

from test.base_vlm_chat import BaseVLMChatCLI


class VLMPretrainChatCLI(BaseVLMChatCLI):

    def get_checkpoint_name(self):
        return "pretrain_vlm.pth"

    def prepare_inputs(self, prompt):
        new_prompt = self.tokenizer.bos_token + prompt
        input_ids = self.tokenizer(new_prompt)['input_ids']
        return torch.tensor(input_ids, device=self.device).unsqueeze(0)

    def on_stream_start(self):
        print('bot: ', end='')


def main():
    VLMPretrainChatCLI().chat()


if __name__ == "__main__":
    main()
