import torch


def image2tensor(image, processor):
    if image.mode in ('RGBA', 'LA'):
        image = image.convert('RGB')
    return processor(images=image, return_tensors="pt")['pixel_values']


def get_rope_angles(dim, end = int(32 * 1024), base = 1e6):
    freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    positions = torch.arange(end, device=freq.device, dtype=torch.float32)
    angles = torch.outer(positions, freq).float()
    return torch.polar(torch.ones_like(angles), angles)

def unite_shape(pos_cis, x):
    shape = [1] * x.ndim
    shape[1] = x.shape[1]
    shape[-1] = x.shape[-1]
    return pos_cis.view(*shape)

def rotary_emb(xq, xk, pos_cis):
    def _apply_rotary(x):
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        pos = unite_shape(pos_cis, x_complex)
        x_rot = torch.view_as_real(x_complex * pos).reshape(*x.shape)
        return x_rot.to(x.dtype)
    return _apply_rotary(xq), _apply_rotary(xk)

def repeat_kv(x: torch.Tensor, num_repeat: int) -> torch.Tensor:
    if num_repeat == 1:
        return x
    batch, seq_len, num_kv_heads, head_dim = x.shape
    return (x.unsqueeze(3).expand(batch, seq_len, num_kv_heads, num_repeat, head_dim).reshape(batch, seq_len, num_kv_heads * num_repeat, head_dim))
