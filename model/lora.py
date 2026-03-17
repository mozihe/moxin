import warnings
from typing import Dict, List, Tuple, Optional
import torch
from torch import nn


class LoRA(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int,
                 alpha: Optional[int] = None, dropout: float = 0.0, fan_in_fan_out: bool = False):
        super().__init__()
        self.rank = rank
        self.alpha = alpha if alpha is not None else rank
        self.scaling = self.alpha / self.rank
        self.fan_in_fan_out = fan_in_fan_out

        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        nn.init.normal_(self.A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(self.dropout(x))) * self.scaling

    @torch.no_grad()
    def merge_into(self, base_linear: nn.Linear):
        W = base_linear.weight
        A = self.A.weight.to(W.dtype).to(W.device)
        B = self.B.weight.to(W.dtype).to(W.device)
        delta = (B @ A) * self.scaling
        if self.fan_in_fan_out:
            delta = delta.t()
        W.add_(delta)

    @torch.no_grad()
    def unmerge_from(self, base_linear: nn.Linear):
        W = base_linear.weight
        A = self.A.weight.to(W.dtype).to(W.device)
        B = self.B.weight.to(W.dtype).to(W.device)
        delta = (B @ A) * self.scaling
        if self.fan_in_fan_out:
            delta = delta.t()
        W.sub_(delta)


class LoRAInjector:
    def __init__(self, model: nn.Module):
        self.model = model
        self.adapters: Dict[str, LoRA] = {}
        self.hooks: Dict[str, torch.utils.hooks.RemovableHandle] = {}
        self.merged: Dict[str, bool] = {}
        self.enabled: Dict[str, bool] = {}
        self._attr_path: Dict[str, str] = {}

    @staticmethod
    def _module_device_dtype(module: nn.Module) -> Tuple[torch.device, torch.dtype]:
        p = next((p for p in module.parameters(recurse=False)), None)
        if p is None:
            p = next((p for p in module.parameters()), None)
        device = p.device if p is not None else torch.device('cpu')
        dtype = p.dtype if p is not None else torch.float32
        return device, dtype

    def _get_parent_module(self, name: str) -> nn.Module:
        parts = name.split('.')
        parent = self.model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        return parent

    def _full_attr_path(self, name: str) -> str:
        parts = name.split('.')
        parent = '.'.join(parts[:-1])
        attr = f"{parts[-1]}_lora"
        return f"{parent}.{attr}" if parent else attr

    def _make_hook(self, lora: LoRA, name: str):
        def hook(_m, inp, out):
            if not self.enabled.get(name, True):
                return out
            if self.merged.get(name, False):
                return out
            return out + lora(inp[0])
        return hook

    def attach(self, target_modules: List[str], rank: int = 16, alpha: Optional[int] = None,
               dropout: float = 0.0, fan_in_fan_out: bool = False):
        modules: Dict[str, nn.Module] = dict(self.model.named_modules())

        for name in target_modules:
            module = modules.get(name, None)
            if module is None:
                warnings.warn(f"LoRA: Module '{name}' not found in model, skipping")
                continue
            if not isinstance(module, nn.Linear):
                warnings.warn(f"LoRA: Module '{name}' is {type(module).__name__}, not nn.Linear, skipping")
                continue
            if name in self.adapters:
                continue

            in_f, out_f = module.in_features, module.out_features
            lora = LoRA(in_f, out_f, rank=rank, alpha=alpha,
                        dropout=dropout, fan_in_fan_out=fan_in_fan_out)

            parent = self._get_parent_module(name)
            lora_attr = f"{name.split('.')[-1]}_lora"
            setattr(parent, lora_attr, lora)
            self._attr_path[name] = self._full_attr_path(name)

            dev, dt = self._module_device_dtype(module)
            lora.to(device=dev, dtype=dt)
            module.weight.requires_grad_(False)
            if module.bias is not None:
                module.bias.requires_grad_(False)

            self.adapters[name] = lora
            self.merged[name] = False
            self.enabled[name] = True
            h = module.register_forward_hook(self._make_hook(lora, name))
            self.hooks[name] = h

    def detach(self):
        self.unmerge_all()
        for h in self.hooks.values():
            h.remove()
        self.hooks.clear()
        for name in list(self.adapters.keys()):
            full = self._attr_path.get(name)
            if full:
                parts = full.split('.')
                parent = self.model
                for s in parts[:-1]:
                    parent = getattr(parent, s)
                if hasattr(parent, parts[-1]):
                    delattr(parent, parts[-1])
        self.adapters.clear()
        self._attr_path.clear()
        self.merged.clear()
        self.enabled.clear()

    def enable(self, name: Optional[str] = None):
        if name is not None:
            if name in self.enabled:
                self.enabled[name] = True
        else:
            for n in self.adapters:
                self.enabled[n] = True

    def disable(self, name: Optional[str] = None):
        if name is not None:
            if name in self.enabled:
                self.enabled[name] = False
        else:
            for n in self.adapters:
                self.enabled[n] = False

    @torch.no_grad()
    def merge_all(self):
        for name, lora in self.adapters.items():
            if self.merged.get(name, False):
                continue
            module = dict(self.model.named_modules())[name]
            lora.merge_into(module)
            self.merged[name] = True

    @torch.no_grad()
    def unmerge_all(self):
        for name, lora in self.adapters.items():
            if not self.merged.get(name, False):
                continue
            module = dict(self.model.named_modules())[name]
            lora.unmerge_from(module)
            self.merged[name] = False

    def lora_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {}
        for name, lora in self.adapters.items():
            prefix = self._attr_path[name]
            for k, v in lora.state_dict().items():
                sd[f"{prefix}.{k}"] = v
            sd[f"{prefix}._alpha"] = torch.tensor(lora.alpha, dtype=torch.int64)
            sd[f"{prefix}._rank"] = torch.tensor(lora.rank, dtype=torch.int64)
        return sd

    def load_lora_state_dict(self, state: Dict[str, torch.Tensor], strict: bool = True):
        for name, lora in self.adapters.items():
            prefix = self._attr_path[name]
            saved_rank = state.get(f"{prefix}._rank")
            saved_alpha = state.get(f"{prefix}._alpha")
            if saved_rank is not None and saved_rank.item() != lora.rank:
                raise ValueError(f"Rank mismatch for '{name}': saved={saved_rank.item()}, current={lora.rank}")
            if saved_alpha is not None and saved_alpha.item() != lora.alpha:
                warnings.warn(f"Alpha mismatch for '{name}': saved={saved_alpha.item()}, current={lora.alpha}")

            prefix_dot = prefix + "."
            sub = {k[len(prefix_dot):]: v for k, v in state.items() if k.startswith(prefix_dot)}
            sub = {k: v for k, v in sub.items() if k in lora.state_dict().keys()}
            missing, unexpected = lora.load_state_dict(sub, strict=False)
            if strict and (missing or unexpected):
                raise RuntimeError(f"Load LoRA for '{name}' failed. missing={missing}, unexpected={unexpected}")

    def trainable_parameters(self):
        for lora in self.adapters.values():
            yield from lora.parameters()


def find_linear_targets(model: nn.Module, name_patterns: Optional[List[str]] = None) -> List[str]:
    out: List[str] = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and (not name_patterns or any(p in name for p in name_patterns)):
            out.append(name)
    return out
