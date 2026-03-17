import torch

from test.base_chat import BaseChatCLI


class PretrainChatCLI(BaseChatCLI):

    def get_checkpoint_name(self):
        return "pretrain.pth"

    def prepare_inputs(self, prompt):
        new_prompt = self.tokenizer.bos_token + prompt
        input_ids = self.tokenizer(new_prompt)['input_ids']
        return torch.tensor(input_ids, device=self.device).unsqueeze(0)


def main():
    PretrainChatCLI().chat()


if __name__ == "__main__":
    main()
