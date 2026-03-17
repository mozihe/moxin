import os

import torch
from torch import optim
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer

from config.moxin_config import MoXinConfig
from dataset.script.vlm_dataset import VLMDataset
from model.moxin_vlm_model import MoXinVLM
from train.base_trainer import BaseTrainer
from train.utils import train_epoch_vlm


class VLMPretrainTrainer(BaseTrainer):
    description = "MoXin VLM Pretraining"

    def add_arguments(self):
        self.parser.set_defaults(
            learning_rate=5e-4,
            warmup_ratio=0.1,
            accumulation_steps=1,
            model_name='pretrain_vlm',
            batch_size=64,
            epochs=4
        )
        self.parser.add_argument("--data_path", type=str, default="dataset/data/pretrain_vlm_data.parquet")
        self.parser.add_argument("--lm_checkpoint", type=str, default=None)

    def build_components(self, lm_config, args, device):
        tokenizer = AutoTokenizer.from_pretrained('tokenizer/moxin_tokenizer')
        model = MoXinVLM(lm_config)
        
        if args.lm_checkpoint:
            ckp = args.lm_checkpoint
        else:
            ckp = f'{args.out_dir}/sft02.pth'
        
        if os.path.exists(ckp):
            state_dict = torch.load(ckp, map_location=device)
            model.load_state_dict(state_dict, strict=False)

        for name, param in model.named_parameters():
            if 'vision_proj' not in name:
                param.requires_grad = False
        
        if hasattr(model, "layers"):
            for layer in model.layers[-2:]:
                for param in layer.parameters():
                    param.requires_grad = True

        model = model.to(device)

        dataset = VLMDataset(
            args.data_path,
            tokenizer,
            preprocess=model.processor,
            image_special_token=model.image_special_token,
            max_length=lm_config.max_seq_len
        )
        return model, tokenizer, dataset

    def configure_optimizer(self, model, args):
        return optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate)

    def run(self):
        args = self.parse_args()
        lm_config = MoXinConfig()
        os.makedirs(args.out_dir, exist_ok=True)
        device, distributed, rank, _local_rank, world_size = self._setup_device(args)
        ctx = self._create_context(device)
        self._seed_everything(args.seed, device, rank)
        model, tokenizer, dataset = self.build_components(lm_config, args, device)
        if distributed:
            model._ddp_params_and_buffers_to_ignore = {"pos_cis"}
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[device.index] if device.type == 'cuda' else None,
                output_device=device.index if device.type == 'cuda' else None,
                find_unused_parameters=True,
                gradient_as_bucket_view=True
            )
        train_loader = self.create_dataloader(dataset, args, distributed, rank, world_size, device)
        use_fp16 = device.type == "cuda" and not torch.cuda.is_bf16_supported()
        scaler = torch.amp.GradScaler(enabled=use_fp16)
        optimizer = self.configure_optimizer(model, args)
        for epoch in range(args.epochs):
            if distributed and isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)
            train_epoch_vlm(epoch, train_loader, device, args, optimizer, model, scaler, ctx, is_main_process=(rank == 0), distributed=distributed, world_size=world_size)
        if rank == 0:
            model_to_save = model.module if hasattr(model, 'module') else model
            state_dict = model_to_save.state_dict()
            clean_state_dict = {
                key: value for key, value in state_dict.items() if not key.startswith('vision_encoder.')
            }
            torch.save(clean_state_dict, f'{args.out_dir}/{args.model_name}.pth')
        self._cleanup_distributed(distributed)


if __name__ == "__main__":
    VLMPretrainTrainer().run()
