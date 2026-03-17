from transformers import AutoTokenizer

from dataset.script.pretrain_dataset import PretrainDataset
from model.moxin_model import MoXinModel
from train.base_trainer import BaseTrainer


class PretrainTrainer(BaseTrainer):
    description = "MoXin Pretraining"

    def add_arguments(self):
        self.parser.add_argument('--data_path', type=str, default='dataset/data/pretrain_data.jsonl')

    def build_components(self, lm_config, args, device):
        tokenizer = AutoTokenizer.from_pretrained('tokenizer/moxin_tokenizer')
        model = MoXinModel(lm_config).to(device)
        dataset = PretrainDataset(
            args.data_path,
            tokenizer,
            max_length=lm_config.max_seq_len,
        )
        return model, tokenizer, dataset


if __name__ == "__main__":
    PretrainTrainer().run()
