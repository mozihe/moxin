import os

import torch
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer

from config.moxin_config import MoXinConfig
from dataset.script.vla_dataset import VLADataset
from model.moxin_vla_model import MoXinVLA
from train.base_trainer import BaseTrainer
from train.utils import EMA, train_epoch_vla


class VLATrainer(BaseTrainer):
    description = "MoXin VLA Training"

    def add_arguments(self):
        self.parser.set_defaults(
            learning_rate=1e-4, min_lr=1e-6, accumulation_steps=1,
            batch_size=64, epochs=15,
            warmup_ratio=0.05, log_interval=10, save_interval=500,
        )
        self.parser.add_argument("--task", type=str, default="libero_spatial")
        self.parser.add_argument("--data_path", type=str, default="")
        self.parser.add_argument("--norm_stats_path", type=str, default="")
        self.parser.add_argument("--vlm_checkpoint", type=str, default="out/sft_vlm.pth")
        self.parser.add_argument("--action_chunk_size", type=int, default=16)
        self.parser.add_argument("--action_loss_weight", type=float, default=2.0)
        self.parser.add_argument("--freeze_lm_layers", type=int, default=8)
        self.parser.add_argument("--max_length", type=int, default=0)
        self.parser.add_argument("--ema_decay", type=float, default=0.999)
        self.parser.add_argument("--num_obs_frames", type=int, default=2)
        self.parser.add_argument("--proprio_drop_rate", type=float, default=0.1)
        self.parser.add_argument("--action_expert_layers", type=int, default=3)

    def build_components(self, lm_config, args, device):
        tokenizer = AutoTokenizer.from_pretrained('tokenizer/moxin_tokenizer')
        model = MoXinVLA(
            lm_config, action_chunk_size=args.action_chunk_size,
            action_expert_layers=args.action_expert_layers,
            proprio_drop_rate=args.proprio_drop_rate,
        )

        ckp = args.vlm_checkpoint
        if ckp and os.path.exists(ckp):
            state_dict = torch.load(ckp, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            print(f"Loaded VLM checkpoint from {ckp}")

        n_freeze = min(args.freeze_lm_layers, len(model.layers))
        for i, layer in enumerate(model.layers):
            if i < n_freeze:
                for param in layer.parameters():
                    param.requires_grad = False

        model = model.to(device)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Parameters: total={total:,}  trainable={trainable:,}")

        max_length = args.max_length
        if max_length <= 0:
            max_length = 196 * args.num_obs_frames + 88
        dataset = VLADataset(
            args.data_path, tokenizer, preprocess=model.processor,
            max_length=max_length, action_chunk_size=args.action_chunk_size,
            image_special_token=model.image_special_token,
            num_obs_frames=args.num_obs_frames,
        )
        return model, tokenizer, dataset

    def configure_optimizer(self, model, args):
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.01)

    def run(self):
        args = self.parse_args()
        if not args.data_path:
            args.data_path = f"dataset/data/{args.task}.hdf5"
        if not args.norm_stats_path:
            args.norm_stats_path = f"{args.out_dir}/norm_stats_{args.task}.pt"
        if not args.model_name or args.model_name == 'pretrain':
            args.model_name = f"vla_{args.task}"
        lm_config = MoXinConfig()
        os.makedirs(args.out_dir, exist_ok=True)
        device, distributed, rank, _local_rank, world_size = self._setup_device(args)
        ctx = self._create_context(device)
        self._seed_everything(args.seed, device, rank)
        print(f"Task: {args.task}  Data: {args.data_path}")
        model, tokenizer, dataset = self.build_components(lm_config, args, device)

        if distributed:
            model._ddp_params_and_buffers_to_ignore = {"pos_cis"}
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[device.index] if device.type == 'cuda' else None,
                output_device=device.index if device.type == 'cuda' else None,
                find_unused_parameters=True, gradient_as_bucket_view=True,
            )

        train_loader = self.create_dataloader(dataset, args, distributed, rank, world_size, device)
        use_fp16 = device.type == "cuda" and not torch.cuda.is_bf16_supported()
        scaler = torch.amp.GradScaler(enabled=use_fp16)
        optimizer = self.configure_optimizer(model, args)
        ema = EMA(model, decay=args.ema_decay)

        for epoch in range(args.epochs):
            if distributed and isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)
            train_epoch_vla(
                epoch, train_loader, device, args, optimizer, model, scaler, ctx,
                is_main_process=(rank == 0), distributed=distributed, world_size=world_size,
                ema=ema,
            )

        if rank == 0:
            model_to_save = model.module if hasattr(model, 'module') else model
            ema.apply_to(model_to_save)
            state_dict = model_to_save.state_dict()
            clean_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('vision_encoder.')}
            torch.save(clean_state_dict, f'{args.out_dir}/{args.model_name}.pth')
            def _to_torch(stats):
                return {k: torch.from_numpy(v) for k, v in stats.items()}
            torch.save({'action': _to_torch(dataset.action_stats),
                        'proprio': _to_torch(dataset.proprio_stats)}, args.norm_stats_path)

        self._cleanup_distributed(distributed)


if __name__ == "__main__":
    VLATrainer().run()
