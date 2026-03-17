import argparse
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config.moxin_config import MoXinConfig
from train.utils import train_epoch


class BaseTrainer:
    description = "MoXin Training"

    def __init__(self):
        self.parser = argparse.ArgumentParser(description=self.description)
        self._add_common_args()
        self.add_arguments()

    def _add_common_args(self):
        parser = self.parser
        parser.add_argument("--out_dir", type=str, default="out")
        parser.add_argument("--epochs", type=int, default=2)
        parser.add_argument("--batch_size", type=int, default=64)
        parser.add_argument("--learning_rate", type=float, default=5e-4)
        parser.add_argument("--accumulation_steps", type=int, default=8)
        parser.add_argument("--grad_clip", type=float, default=1.0)
        parser.add_argument("--log_interval", type=int, default=100)
        parser.add_argument("--save_interval", type=int, default=100)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--model_name", type=str, default="pretrain")
        parser.add_argument("--distributed_backend", type=str, default="nccl")
        parser.add_argument("--warmup_ratio", type=float, default=0.02)
        parser.add_argument("--min_lr", type=float, default=1e-5)

    def add_arguments(self):
        pass

    def parse_args(self):
        return self.parser.parse_args()

    def build_components(self, lm_config, args, device):
        raise NotImplementedError

    def _seed_everything(self, seed, device, rank):
        full_seed = seed + rank
        torch.manual_seed(full_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(full_seed)
            torch.cuda.manual_seed_all(full_seed)

    def _create_context(self, device):
        if device.type != "cuda":
            return nullcontext()
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=amp_dtype)

    def create_dataloader(self, dataset, args, distributed, rank, world_size, device, num_workers=4):
        sampler = None
        if distributed:
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        should_shuffle = (sampler is None)
        return DataLoader(dataset, batch_size=args.batch_size, pin_memory=(device.type == "cuda"), drop_last=True, shuffle=should_shuffle, sampler=sampler, num_workers=num_workers)

    def configure_optimizer(self, model, args):
        return optim.AdamW(model.parameters(), lr=args.learning_rate)

    def _setup_device(self, args):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        distributed = world_size > 1
        backend = args.distributed_backend
        if distributed and not dist.is_initialized():
            if not torch.cuda.is_available() and backend == "nccl":
                backend = "gloo"
            dist.init_process_group(backend=backend)
        if distributed:
            if torch.cuda.is_available():
                local_rank = int(os.environ.get("LOCAL_RANK", 0))
                device = torch.device("cuda", local_rank)
                torch.cuda.set_device(local_rank)
            else:
                local_rank = int(os.environ.get("LOCAL_RANK", 0))
                device = torch.device("cpu")
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            rank = 0
            local_rank = 0 if device.type == 'cuda' else -1
            world_size = 1
        return device, distributed, rank, local_rank, world_size

    def _cleanup_distributed(self, distributed):
        if distributed and dist.is_initialized():
            dist.destroy_process_group()

    def run(self):
        args = self.parse_args()
        lm_config = MoXinConfig()
        os.makedirs(args.out_dir, exist_ok=True)
        device, distributed, rank, _local_rank, world_size = self._setup_device(args)
        ctx = self._create_context(device)
        self._seed_everything(args.seed, device, rank)
        model, tokenizer, dataset = self.build_components(lm_config, args, device)
        if distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None, output_device=device.index if device.type == 'cuda' else None, find_unused_parameters=True, gradient_as_bucket_view=True)
        train_loader = self.create_dataloader(dataset, args, distributed, rank, world_size, device)
        use_fp16 = device.type == "cuda" and not torch.cuda.is_bf16_supported()
        scaler = torch.amp.GradScaler(enabled=use_fp16)
        optimizer = self.configure_optimizer(model, args)
        for epoch in range(args.epochs):
            if distributed and isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)
            train_epoch(epoch, train_loader, device, args, optimizer, model, scaler, ctx, is_main_process=(rank == 0), distributed=distributed, world_size=world_size)
        # Always save final model after training
        if rank == 0:
            model_to_save = model.module if hasattr(model, 'module') else model
            torch.save(model_to_save.state_dict(), f'{args.out_dir}/{args.model_name}.pth')
        self._cleanup_distributed(distributed)
