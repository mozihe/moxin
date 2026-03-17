import os
import torch
import torch.distributed as dist
from torch import amp
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer

from train.base_trainer import BaseTrainer
from model.lora import LoRAInjector, find_linear_targets
from model.moxin_model import MoXinModel
from dataset.script.sft_dataset import SFTDataset
from config.moxin_config import MoXinConfig
from train.utils import train_epoch_lora


class LoRATrainer(BaseTrainer):
    description = "MoXin LoRA Training"

    def add_arguments(self):
        self.parser.set_defaults(
            learning_rate=1e-4,
            batch_size=32,
            epochs=50,
            log_interval=1,
            save_interval=1,
            accumulation_steps=1,
            model_name='moxin-lora'
        )

        self.parser.add_argument('--tokenizer_dir', type=str, default='tokenizer/moxin_tokenizer')
        self.parser.add_argument('--data_path', type=str, default='dataset/data/lora_identity.jsonl')
        self.parser.add_argument('--resume_base', type=str, default='out/sft02.pth')

        self.parser.add_argument('--lora_rank', type=int, default=16)
        self.parser.add_argument('--lora_alpha', type=int, default=16)
        self.parser.add_argument('--lora_dropout', type=float, default=0.05)
        self.parser.add_argument('--save_lora_each_epoch', action='store_true', default=False)

        self.parser.add_argument('--lora_patterns', type=str, nargs='*', default=None)

    def build_components(self, lm_config, args, device):
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)

        model = MoXinModel(lm_config)
        if os.path.isfile(args.resume_base):
            state_dict = torch.load(args.resume_base, map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
        model.to(device)

        # Freeze all base model parameters before attaching LoRA
        for param in model.parameters():
            param.requires_grad_(False)

        self.injector = LoRAInjector(model)
        targets = find_linear_targets(model, args.lora_patterns)
        self.injector.attach(
            targets,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            fan_in_fan_out=False,
        )

        dataset = SFTDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len)
        return model, tokenizer, dataset

    def configure_optimizer(self, model, args):
        params = list(self.injector.trainable_parameters())
        return torch.optim.AdamW(params, lr=args.learning_rate)

    def run(self):
        args = self.parse_args()
        lm_config = MoXinConfig()
        os.makedirs(args.out_dir, exist_ok=True)

        device, distributed, rank, _local_rank, world_size = self._setup_device(args)
        ctx = self._create_context(device)
        self._seed_everything(args.seed, device, rank)

        model, tokenizer, dataset = self.build_components(lm_config, args, device)

        if distributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[device.index] if device.type == 'cuda' else None,
                output_device=device.index if device.type == 'cuda' else None,
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
            )

        train_loader = self.create_dataloader(dataset, args, distributed, rank, world_size, device)
        use_fp16 = device.type == "cuda" and not torch.cuda.is_bf16_supported()
        scaler = amp.GradScaler(enabled=use_fp16)
        optimizer = self.configure_optimizer(model, args)

        for epoch in range(args.epochs):
            if distributed and isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)

            train_epoch_lora(
                epoch, train_loader, device, args, optimizer, model, scaler, ctx,
                injector=self.injector,
                is_main_process=(rank == 0),
                distributed=distributed,
                world_size=world_size
            )

            if rank == 0 and args.save_lora_each_epoch:
                torch.save(
                    self.injector.lora_state_dict(),
                    f"{args.out_dir}/{args.model_name}.pt",
                )

        # Always save final LoRA weights after training
        if rank == 0:
            torch.save(
                self.injector.lora_state_dict(),
                f"{args.out_dir}/{args.model_name}.pt",
            )

        self._cleanup_distributed(distributed)


if __name__ == "__main__":
    LoRATrainer().run()
