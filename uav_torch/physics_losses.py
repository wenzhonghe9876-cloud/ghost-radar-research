"""Differentiable SI-unit losses. No targets enter network forward or matching.

Terms are (numerator, count). Supervised position/velocity retain the ORIGINAL
sum-of-three-components convention. Geometry/motion average components.
"""
import math
import torch
import torch.distributed as dist
from torch.nn import functional as F

TERM_NAMES = ('classification', 'position', 'velocity', 'geometry', 'motion')


def global_mean(term):
    numerator, count = term
    count = count.detach().clone()
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(count)
    # DDP averages gradients. This yields global valid-sample mean gradients.
    return world * numerator / count.clamp_min(1)


def true_mask(prediction, targets):
    return prediction['mask'] & targets['label_mask'] & (targets['labels'][..., 0] == 1)


def supervised_terms(prediction, targets):
    mask = prediction['mask'] & targets['label_mask']
    labels = targets['labels']
    classes = labels[..., 0].long()
    ce = F.cross_entropy(prediction['class_logits'].reshape(-1, 4),
                         classes.reshape(-1), reduction='none').reshape(mask.shape)
    real = true_mask(prediction, targets)
    result = {'classification': ((ce * mask).sum(), mask.sum().float())}
    for name, field, sl in (('position', 'position', slice(7, 10)),
                            ('velocity', 'velocity', slice(10, 13))):
        error = (prediction[field].float() - labels[..., sl]) / 10.
        loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none').sum(-1)
        result[name] = ((loss * real).sum(), real.sum().float())
    return result


def wrap_period(error, period):
    angle = error * (2 * math.pi) / period
    return torch.atan2(angle.sin(), angle.cos()) * period / (2 * math.pi)


def geometry_term(prediction, inputs, targets):
    pc = inputs['point_cloud'][:, -1].float()
    d = prediction['position'].float() - inputs['bs_positions'][:, -1, :, None, :].float()
    mask = true_mask(prediction, targets) & (d.norm(dim=-1) > 1e-4) & (d[..., :2].norm(dim=-1) > 1e-4)
    # atan2(0,0) has undefined derivatives even on padded rows; use safe vectors.
    fallback = torch.zeros_like(d)
    fallback[..., 0] = 1.
    d = torch.where(mask[..., None], d, fallback)
    r = d.norm(dim=-1)
    horizontal = d[..., :2].square().sum(-1).clamp_min(1e-12).sqrt()
    az = torch.atan2(d[..., 1], d[..., 0])
    el = torch.atan2(d[..., 2], horizontal)
    vr = (d / r[..., None] * prediction['velocity'].float()).sum(-1)
    vmax = inputs['radar_meta'][:, -1, 1, None, None].float()
    errors = torch.stack((r - pc[..., 3], wrap_period(az - pc[..., 4], 2 * math.pi),
                          el - pc[..., 5], wrap_period(vr - pc[..., 6], 2 * vmax)), -1)
    floor = pc.new_tensor([.05, 1e-3, 1e-3, .05])
    sigma = torch.maximum(pc[..., 8:12].detach(), floor)
    residual = errors / sigma
    loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction='none').sum(-1)
    return (loss * mask).sum(), 4 * mask.sum().float()


@torch.no_grad()
def observed_pairs(inputs, gate_m=10.):
    """Per-station one-to-one mutual nearest neighbours; IDs/labels are NOT read."""
    pc = inputs['point_cloud']; n, _, b, p, _ = pc.shape
    valid = inputs['point_mask'] & inputs['bs_mask'][..., None]
    current, previous = pc[:, -1, ..., :3], pc[:, -2, ..., :3]
    distance = torch.cdist(current.reshape(n*b, p, 3).float(),
                           previous.reshape(n*b, p, 3).float()).reshape(n, b, p, p)
    distance = distance.masked_fill(~valid[:, -1, ..., None], float('inf'))
    distance = distance.masked_fill(~valid[:, -2, :, None, :], float('inf'))
    cost, index = distance.min(-1)
    reverse = distance.argmin(-2)
    query = torch.arange(p, device=pc.device)[None, None, :]
    paired = valid[:, -1] & (cost < gate_m) & (reverse.gather(-1, index) == query)
    return index, paired


def gather_previous(value, index):
    return value.gather(2, index[..., None].expand(*index.shape, value.shape[-1]))


def motion_term(current, previous, batch, gate_m=10., pos_scale=1., vel_scale=5., max_dt=.2):
    index, pair = observed_pairs(batch['inputs'], gate_m)
    truth = batch['targets']; old_truth = batch['previous_targets']
    old_valid = true_mask(previous, old_truth).gather(-1, index)
    # Training-only rejection of erroneous observation edges, never oracle matching.
    same_id = truth['labels'][..., 1] == old_truth['labels'][..., 1].gather(-1, index)
    dt = (batch['inputs']['time'][:, -1] - batch['inputs']['time'][:, -2]).float()
    mask = pair & true_mask(current, truth) & old_valid & same_id
    mask = mask & ((dt > 0) & (dt <= max_dt))[:, None, None]
    old_p = gather_previous(previous['position'], index)
    old_v = gather_previous(previous['velocity'], index)
    ep = (current['position'] - old_p - dt[:, None, None, None] * old_v) / pos_scale
    ev = (current['velocity'] - old_v) / vel_scale
    residual = torch.cat((ep, ev), -1).float()
    loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction='none').sum(-1)
    return (loss * mask).sum(), 6 * mask.sum().float()


def soft_geometry_term(prediction, inputs, targets):
    """Cheap differentiable Cartesian/radial consistency, training only.

    The observed Cartesian point is already reconstructed from range/angles.
    This is a weaker surrogate for full angular and wrapped-Doppler likelihood.
    """
    pc = inputs['point_cloud'][:, -1].float()
    bs = inputs['bs_positions'][:, -1, :, None, :].float()
    ray = pc[..., :3] - bs
    unit = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1e-5)
    sigma_r = pc[..., 8].detach().clamp_min(.05)
    sigma_angle = pc[..., 9:11].detach().amax(-1).clamp_min(1e-3)
    scale = (sigma_r + pc[..., 3].abs() * sigma_angle).clamp_min(.1)
    position_error = ((prediction['position'].float() - pc[..., :3]) / scale[..., None]).square().sum(-1)
    # Ignore wrapped radial velocity: its unwrapped branch cannot be inferred cheaply.
    # The supervised velocity term still applies to every real candidate.
    mask = true_mask(prediction, targets)
    penalty = torch.sqrt(1 + position_error) - 1
    return (penalty * mask).sum(), mask.sum().float()


def loss_terms(current, previous, batch, motion_gate=10., motion_pos_scale=1.,
               motion_vel_scale=5., motion_max_dt=.2, geometry_mode='full',
               use_geometry=True, use_motion=True):
    terms = supervised_terms(current, batch['targets'])
    if not use_geometry:
        zero = current['position'].sum() * 0
        terms['geometry'] = zero, zero.detach()
    else:
        if geometry_mode not in ('full', 'soft'): raise ValueError('geometry_mode must be full or soft')
        terms['geometry'] = (soft_geometry_term if geometry_mode == 'soft' else geometry_term)(current, batch['inputs'], batch['targets'])
    if previous is None or not use_motion:
        zero = current['position'].sum() * 0 + current['velocity'].sum() * 0
        terms['motion'] = zero, zero.detach()
    else:
        terms['motion'] = motion_term(current, previous, batch, motion_gate,
                                      motion_pos_scale, motion_vel_scale, motion_max_dt)
    return terms


def weight_at(step, maximum, warmup_steps, start_step=0):
    if warmup_steps <= 0:
        return maximum if step >= start_step else 0.
    return maximum * min(1., max(0., (step - start_step) / max(1, warmup_steps)))
