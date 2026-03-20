import math
import time

import torch
import torch.distributed as dist
from torch import nn


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        src = model.module if hasattr(model, 'module') else model
        for name, p in src.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.data.clone()

    def update(self, model):
        src = model.module if hasattr(model, 'module') else model
        for name, p in src.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(p.data, 1.0 - self.decay)

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def apply_to(self, model):
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.data.copy_(self.shadow[name])


def get_lr(current_step: int, total_steps: int, base_lr: float, warmup_steps: int = 0, min_lr: float = 0.0):
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(int(warmup_steps), 0)
    min_lr = float(min_lr)

    if warmup_steps > 0 and current_step < warmup_steps:
        return base_lr * (current_step + 1) / warmup_steps

    remain = total_steps - warmup_steps
    if remain <= 0:
        return min_lr

    t = min(max(current_step - warmup_steps, 0), remain)
    cosine = 0.5 * (1.0 + math.cos(math.pi * t / remain))
    return min_lr + (base_lr - min_lr) * cosine

def train_epoch(epoch, train_loader, device, args, optimizer, model, scaler, ctx, *, is_main_process=True, distributed=False, world_size=1):
    model.train()
    iter_per_epoch = len(train_loader)
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    start_time = time.time()

    for step, (X, Y, loss_mask) in enumerate(train_loader):
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        loss_mask = loss_mask.to(device, non_blocking=True).float()

        warmup_steps = max(1, int(args.warmup_ratio * args.epochs * iter_per_epoch))

        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate, warmup_steps, args.min_lr)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        with ctx:
            logits, _, aux_loss = model(X)
            loss = loss_fct(logits.view(-1, logits.size(-1)), Y.view(-1)).view(Y.size())
            denom = loss_mask.sum().clamp_min(1.0)
            loss = (loss * loss_mask).sum() / denom
            loss = loss + aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if (step % args.log_interval) == 0:
            spend_time = time.time() - start_time
            local_loss_scalar = loss.item() * args.accumulation_steps

            if distributed and dist.is_initialized():
                loss_tensor = torch.tensor([local_loss_scalar], device=device)
                dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
                avg_loss_scalar = (loss_tensor.item() / world_size)
            else:
                avg_loss_scalar = local_loss_scalar

            done_in_epoch = step + 1
            remain_in_epoch = max(iter_per_epoch - done_in_epoch, 0)
            eta_epoch = spend_time / max(done_in_epoch, 1) * remain_in_epoch
            eta_m, eta_s = int(eta_epoch // 60), int(eta_epoch % 60)

            if is_main_process:
                print(
                    'Epoch:[{}/{}]({}/{}) loss:{:.3f} lr:{:.12f} ETA:{}m{}s'.format(
                        epoch + 1,
                        args.epochs,
                        step,
                        iter_per_epoch,
                        avg_loss_scalar,
                        optimizer.param_groups[-1]['lr'],
                        eta_m, eta_s
                    )
                )

        if is_main_process and ((step + 1) % args.save_interval == 0):
            ckp = f'{args.out_dir}/{args.model_name}.pth'
            model_to_save = model.module if hasattr(model, 'module') else model
            state_dict = model_to_save.state_dict()
            torch.save(state_dict, ckp)

def train_epoch_lora(epoch, train_loader, device, args, optimizer, model, scaler, ctx, *, injector, is_main_process=True, distributed=False, world_size=1):
    model.train()
    iter_per_epoch = len(train_loader)
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    start_time = time.time()

    for step, (X, Y, loss_mask) in enumerate(train_loader):
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        loss_mask = loss_mask.to(device, non_blocking=True).float()

        warmup_steps = max(1, int(float(args.warmup_ratio) * args.epochs * iter_per_epoch))

        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate, warmup_steps, args.min_lr)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        with ctx:
            logits, _, aux_loss = model(X)
            loss = loss_fct(logits.view(-1, logits.size(-1)), Y.view(-1)).view(Y.size())
            denom = loss_mask.sum().clamp_min(1.0)
            loss = (loss * loss_mask).sum() / denom
            loss = loss + aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(injector.trainable_parameters()), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if (step % args.log_interval) == 0:
            spend_time = time.time() - start_time
            local_loss_scalar = loss.item() * args.accumulation_steps

            if distributed and dist.is_initialized():
                loss_tensor = torch.tensor([local_loss_scalar], device=device)
                dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
                avg_loss_scalar = (loss_tensor.item() / world_size)
            else:
                avg_loss_scalar = local_loss_scalar

            done_in_epoch = step + 1
            remain_in_epoch = max(iter_per_epoch - done_in_epoch, 0)
            eta_epoch = spend_time / max(done_in_epoch, 1) * remain_in_epoch
            eta_m, eta_s = int(eta_epoch // 60), int(eta_epoch % 60)

            if is_main_process:
                print(
                    'Epoch:[{}/{}]({}/{}) loss:{:.3f} lr:{:.12f} ETA:{}m{}s'.format(
                        epoch + 1,
                        args.epochs,
                        step,
                        iter_per_epoch,
                        avg_loss_scalar,
                        optimizer.param_groups[-1]['lr'],
                        eta_m, eta_s
                    )
                )

        if is_main_process and ((step + 1) % args.save_interval == 0):
            lora_ckp = f'{args.out_dir}/{args.model_name}.pt'
            torch.save(injector.lora_state_dict(), lora_ckp)

def train_epoch_vlm(epoch, train_loader, device, args, optimizer, model, scaler, ctx, *, is_main_process=True, distributed=False, world_size=1):
    model.train()
    iter_per_epoch = len(train_loader)
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    start_time = time.time()

    for step, (X, Y, loss_mask, pixel_tensors) in enumerate(train_loader):
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        loss_mask = loss_mask.to(device, non_blocking=True).float()
        pixel_tensors = pixel_tensors.to(device, non_blocking=True)

        warmup_steps = max(1, int(args.warmup_ratio * args.epochs * iter_per_epoch))

        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate, warmup_steps, args.min_lr)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        with ctx:
            logits, _, aux_loss = model(X, pixel_tensors=pixel_tensors)
            loss = loss_fct(logits.view(-1, logits.size(-1)), Y.view(-1)).view(Y.size())
            denom = loss_mask.sum().clamp_min(1.0)
            loss = (loss * loss_mask).sum() / denom
            loss = loss + aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if (step % args.log_interval) == 0:
            spend_time = time.time() - start_time
            local_loss_scalar = loss.item() * args.accumulation_steps

            if distributed and dist.is_initialized():
                loss_tensor = torch.tensor([local_loss_scalar], device=device)
                dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
                avg_loss_scalar = (loss_tensor.item() / world_size)
            else:
                avg_loss_scalar = local_loss_scalar

            done_in_epoch = step + 1
            remain_in_epoch = max(iter_per_epoch - done_in_epoch, 0)
            eta_epoch = spend_time / max(done_in_epoch, 1) * remain_in_epoch
            eta_m, eta_s = int(eta_epoch // 60), int(eta_epoch % 60)

            if is_main_process:
                print(
                    'Epoch:[{}/{}]({}/{}) loss:{:.3f} lr:{:.12f} ETA:{}m{}s'.format(
                        epoch + 1,
                        args.epochs,
                        step,
                        iter_per_epoch,
                        avg_loss_scalar,
                        optimizer.param_groups[-1]['lr'],
                        eta_m, eta_s
                    )
                )

        if is_main_process and ((step + 1) % args.save_interval == 0):
            ckp = f'{args.out_dir}/{args.model_name}.pth'
            model_to_save = model.module if hasattr(model, 'module') else model
            state_dict = model_to_save.state_dict()
            clean_state_dict = {
                key: value for key, value in state_dict.items() if not key.startswith('vision_encoder.')
            }
            torch.save(clean_state_dict, ckp)


def train_epoch_vla(epoch, train_loader, device, args, optimizer, model, scaler, ctx, *, is_main_process=True, distributed=False, world_size=1, ema=None):
    model.train()
    iter_per_epoch = len(train_loader)
    start_time = time.time()
    action_loss_weight = getattr(args, 'action_loss_weight', 2.0)

    for step, (X, pixel_tensors, actions, proprio, action_mask, context_mask) in enumerate(train_loader):
        X = X.to(device, non_blocking=True)
        pixel_tensors = pixel_tensors.to(device, non_blocking=True)
        actions = actions.to(device, non_blocking=True)
        proprio = proprio.to(device, non_blocking=True)
        action_mask = action_mask.to(device, non_blocking=True)
        context_mask = context_mask.to(device, non_blocking=True)

        warmup_steps = max(1, int(args.warmup_ratio * args.epochs * iter_per_epoch))
        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate, warmup_steps, args.min_lr)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        with ctx:
            _, _, _, aux_loss, act_loss = model(
                X, pixel_tensors=pixel_tensors, proprio=proprio, actions=actions,
                action_mask=action_mask, context_mask=context_mask,
            )
            loss = (action_loss_weight * act_loss + aux_loss) / args.accumulation_steps

        scaler.scale(loss).backward()

        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        if (step % args.log_interval) == 0:
            spend_time = time.time() - start_time
            local_act = act_loss.item()

            if distributed and dist.is_initialized():
                loss_tensor = torch.tensor([local_act], device=device)
                dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
                loss_tensor /= world_size
                local_act = loss_tensor.item()

            done = step + 1
            remain = max(iter_per_epoch - done, 0)
            eta = spend_time / max(done, 1) * remain
            eta_m, eta_s = int(eta // 60), int(eta % 60)

            if is_main_process:
                print(
                    'Epoch:[{}/{}]({}/{}) act:{:.4f} lr:{:.7f} ETA:{}m{}s'.format(
                        epoch + 1, args.epochs, step, iter_per_epoch,
                        local_act, optimizer.param_groups[-1]['lr'], eta_m, eta_s
                    )
                )

        if is_main_process and ((step + 1) % args.save_interval == 0):
            ckp = f'{args.out_dir}/{args.model_name}.pth'
            model_to_save = model.module if hasattr(model, 'module') else model
            state_dict = model_to_save.state_dict()
            clean_state_dict = {
                key: value for key, value in state_dict.items()
                if not key.startswith('vision_encoder.')
            }
            torch.save(clean_state_dict, ckp)
