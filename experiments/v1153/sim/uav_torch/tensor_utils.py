import math
import torch


def uniform(frame_ids, tail_shape, seed, stream=0):
    """Counter-based RNG; independent of frame chunks/rank assignment, same-device reproducible."""
    n = math.prod(tail_shape)
    x = (
        frame_ids.to(torch.int64)[:, None] * n
        + torch.arange(n, device=frame_ids.device)[None, :]
    )
    x = (x + int(seed) * 1000003 + stream * 9176) & 0x7FFFFFFF
    x = (x ^ (x >> 16)) * 73244475 & 0x7FFFFFFF
    x = (x ^ (x >> 15)) * 73244475 & 0x7FFFFFFF
    x = x ^ (x >> 16)
    return (((x & 0xFFFFFF).float() + 0.5) / 16777216).reshape(
        len(frame_ids), *tail_shape
    )


def normal(frame_ids, tail_shape, seed, stream=0):
    u = uniform(frame_ids, tail_shape, seed, stream * 2 + 101).clamp_min(1e-7)
    v = uniform(frame_ids, tail_shape, seed, stream * 2 + 102)
    return torch.sqrt(-2 * torch.log(u)) * torch.cos(2 * math.pi * v)


def tree_to(data, device, non_blocking=False):
    if torch.is_tensor(data):
        return data.to(device, non_blocking=non_blocking)
    if isinstance(data, dict):
        return {k: tree_to(v, device, non_blocking) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(tree_to(v, device, non_blocking) for v in data)
    return data


def cat_chunks(chunks):
    return {k: torch.cat([c[k] for c in chunks], dim=0) for k in chunks[0]}


def masked_mean(x, mask, dim):
    return (x * mask).sum(dim) / mask.sum(dim).clamp_min(1)
