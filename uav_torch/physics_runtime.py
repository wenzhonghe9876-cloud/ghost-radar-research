"""Shared training/evaluation helpers for unchanged pg/cnn checkpoint architectures."""
import torch
import torch.distributed as dist
from torch import nn
from dataset_physics import past_prefix
from evaluate import Metrics
from micro_doppler import prepare_micro_inputs
from tensor_utils import tree_to
from physics_losses import TERM_NAMES, loss_terms, true_mask

PATCH_REVISION = 'physics-finetune-v1'


class PairForward(nn.Module):
    """Two prefixes inside ONE DDP forward; previous prediction cannot see last frame."""
    def __init__(self, net, with_previous=False):
        super().__init__()
        self.net = net
        self.with_previous = with_previous

    def forward(self, inputs):
        previous = self.net(past_prefix(inputs)) if self.with_previous else None
        current = self.net(inputs)
        return current, previous


def freeze_batchnorm(net):
    # Running statistics from pretraining: no future-frame BN coupling or double update.
    # Affine BN weights remain trainable.
    for module in net.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def detached_terms(terms):
    return torch.stack([torch.stack((terms[k][0].detach(), terms[k][1].detach()))
                        for k in TERM_NAMES]).double()


def reduce_tensor(tensor):
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def term_report(sums):
    return {k: {'mean': float(sums[i, 0] / sums[i, 1]) if sums[i, 1] > 0 else None,
                'count': int(sums[i, 1])}
            for i, k in enumerate(TERM_NAMES)}


@torch.no_grad()
def evaluate_physics(net, loader, device, with_previous=False, max_batches=None, **motion_options):
    net.eval()
    forward = PairForward(net, with_previous)
    original = Metrics(device)
    sums = torch.zeros((len(TERM_NAMES), 2), device=device, dtype=torch.float64)
    # pos SSE, vel SSE, true count, raw observation SSE, saturated velocity axes,
    # truth velocity > 40 axes, total true axes.
    extra = torch.zeros(8, device=device, dtype=torch.float64)
    for step, batch in enumerate(loader):
        batch = tree_to(batch, device, non_blocking=True)
        if net.__class__.__name__ == 'CNNLSTMMicroDoppler':
            batch['inputs'] = prepare_micro_inputs(batch['inputs'])
        current, previous = forward(batch['inputs'])
        original.update(current, batch['targets'], batch['inputs'])
        sums += detached_terms(loss_terms(current, previous, batch, **motion_options))
        real = true_mask(current, batch['targets']); labels = batch['targets']['labels']
        error = current['position'] - labels[..., 7:10]
        verror = current['velocity'] - labels[..., 10:13]
        measured = batch['inputs']['point_cloud'][:, -1, ..., :3] - labels[..., 7:10]
        extra[0] += (error.square().sum(-1) * real).sum()
        extra[1] += (verror.square().sum(-1) * real).sum()
        extra[2] += real.sum()
        extra[3] += (measured.square().sum(-1) * real).sum()
        extra[4] += ((current['velocity'].abs() > 39.6) & real[..., None]).sum()
        extra[5] += ((labels[..., 10:13].abs() > 40) & real[..., None]).sum()
        extra[6] += 3 * real.sum()
        extra[7] += ((current['position'] - batch['inputs']['point_cloud'][:, -1, ..., :3]).norm(dim=-1) * real).sum()
        if max_batches is not None and step + 1 >= max_batches:
            break
    reduce_tensor(original.values); reduce_tensor(sums); reduce_tensor(extra)
    report = original.compute()
    report.update(all_true_point_count=int(extra[2]),
                  all_true_position_rmse_m=float((extra[0]/extra[2]).sqrt()) if extra[2] else None,
                  all_true_velocity_rmse_mps=float((extra[1]/extra[2]).sqrt()) if extra[2] else None,
                  measurement_position_rmse_m=float((extra[3]/extra[2]).sqrt()) if extra[2] else None,
                  velocity_saturation_axis_fraction=float(extra[4]/extra[6]) if extra[6] else None,
                  truth_velocity_over_40_axis_fraction=float(extra[5]/extra[6]) if extra[6] else None,
                  mean_position_correction_m=float(extra[7]/extra[2]) if extra[2] else None,
                  loss_terms=term_report(sums))
    return report
