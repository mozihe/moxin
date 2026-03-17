import torch
from transformers import AutoTokenizer

from dataset.script.sft_dataset import SFTDataset
from model.moxin_model import MoXinModel
from train.base_trainer import BaseTrainer


class SFTTrainer(BaseTrainer):
    description = "MoXin SFT"

    def add_arguments(self):
        self.parser.set_defaults(learning_rate=5e-5, accumulation_steps=1, model_name='sft02')

    def build_components(self, lm_config, args, device):
        tokenizer = AutoTokenizer.from_pretrained('tokenizer/moxin_tokenizer')
        state_dict = torch.load(f"{args.out_dir}/sft01.pth", map_location=device)
        model = MoXinModel(lm_config)
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        dataset = SFTDataset('dataset/data/sft_data02.jsonl', tokenizer, max_length=lm_config.max_seq_len)
        return model, tokenizer, dataset


if __name__ == "__main__":
    SFTTrainer().run()
