"""Additive fine-tuning entry point, compatible with torch27-md-v1 model weights.

--init-checkpoint: NEW fine-tuning optimizer/schedule from pretrained weights.
--resume: restore an epoch-boundary checkpoint produced by THIS entry point.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler
from dataset_torch import atomic_json
from dataset_physics import PhysicsWindowDataset, physics_loader
from evaluate import build_model, resolve_model_name, require_micro_dataset, BASELINE_REVISION
from train import EvalSampler
from micro_doppler import prepare_micro_inputs
from tensor_utils import tree_to
from physics_losses import TERM_NAMES, global_mean, loss_terms, weight_at
from physics_runtime import (PATCH_REVISION, PairForward, freeze_batchnorm, detached_terms,
                             reduce_tensor, term_report, evaluate_physics)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--init-checkpoint'); source.add_argument('--resume')
    p.add_argument('--model', choices=['pg', 'cnn', 'perception_nophysics', 'cnn_lstm_md'], default='pg')
    p.add_argument('--init-weights', choices=['model', 'ema_model'], default='model')
    p.add_argument('--out', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, default=10, help='TOTAL epochs of this fine-tuning stage, excluding pretraining')
    p.add_argument('--stop-after-epoch', type=int, help='clean early stop for later resume; does not shorten LR schedule')
    p.add_argument('--window', type=int, default=16); p.add_argument('--stride', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=4); p.add_argument('--workers', type=int, default=0)
    p.add_argument('--lr', type=float, default=3e-5); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lambda-geo', type=float, default=.05); p.add_argument('--lambda-motion', type=float, default=0.)
    p.add_argument('--geometry-mode', choices=['full', 'soft'], default='full')
    p.add_argument('--warmup-epochs', type=float, default=2.)
    p.add_argument('--motion-start-epoch', type=float, default=0., help='0-based offset within fine-tuning stage')
    p.add_argument('--motion-gate', type=float, default=10.)
    p.add_argument('--motion-pos-scale', type=float, default=1.)
    p.add_argument('--motion-vel-scale', type=float, default=5.)
    p.add_argument('--motion-max-dt', type=float, default=.2)
    p.add_argument('--ema-alpha', type=float, default=.01)
    p.add_argument('--min-recall', type=float, default=0., help='validation recall floor for best_position selection')
    p.add_argument('--steps-per-epoch', type=int); p.add_argument('--val-batches', type=int)
    p.add_argument('--allow-no-micro', action='store_true')
    return p


def rng_state(device):
    return dict(python=random.getstate(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    random.setstate(state['python']); torch.set_rng_state(state['cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary); os.replace(temporary, path)


def main():
    p = parser(); args = p.parse_args(); args.model = resolve_model_name(args.model)
    if min(args.epochs, args.window, args.stride, args.batch_size) < 1 or args.workers < 0:
        p.error('epochs/window/stride/batch-size must be positive; workers >= 0')
    if args.window < 2 and args.lambda_motion > 0: p.error('Motion requires window >= 2')
    if min(args.lr, args.motion_gate, args.motion_pos_scale, args.motion_vel_scale, args.motion_max_dt) <= 0:
        p.error('Learning rate and motion scales/gates must be positive')
    if min(args.lambda_geo, args.lambda_motion, args.warmup_epochs, args.motion_start_epoch) < 0:
        p.error('Weights and warm-up offsets must be nonnegative')
    if not 0 < args.ema_alpha <= 1 or not 0 <= args.min_recall <= 1: p.error('Invalid EMA/recall')
    if any(v is not None and v < 1 for v in (args.steps_per_epoch, args.val_batches, args.stop_after_epoch)):
        p.error('Batch/step/stop limits must be positive')
    world = int(os.environ.get('WORLD_SIZE', 1)); rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    device = torch.device(f'cuda:{local}' if args.device == 'cuda' else 'cpu')
    if world > 1 and device.type == 'cuda' and os.name == 'nt':
        raise RuntimeError('CUDA DDP requires Linux/WSL2; native Windows: use one GPU')
    if device.type == 'cuda': torch.cuda.set_device(device)
    if world > 1: dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    torch.set_num_threads(2); torch.manual_seed(args.seed); random.seed(args.seed)
    out = Path(args.out)
    if args.init_checkpoint and (out/'last.pt').exists():
        raise FileExistsError('Output already contains last.pt; choose a new run directory or --resume')
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    previous = args.lambda_motion > 0
    train = PhysicsWindowDataset(args.manifest, split='train', window=args.window,
                                 stride=args.stride, with_previous=previous)
    val = PhysicsWindowDataset(args.manifest, split='val', window=args.window,
                               stride=args.stride, with_previous=previous)
    require_micro_dataset(train, args.allow_no_micro); require_micro_dataset(val, args.allow_no_micro)
    if len(train) < world or not len(val): raise ValueError('Insufficient train/validation windows')
    sampler = DistributedSampler(train, world, rank, shuffle=True, seed=args.seed) if world > 1 else None
    steps_per_epoch = math.ceil((len(sampler) if sampler is not None else len(train))/args.batch_size)
    if args.steps_per_epoch: steps_per_epoch = min(steps_per_epoch, args.steps_per_epoch)
    motion_options = dict(motion_gate=args.motion_gate, motion_pos_scale=args.motion_pos_scale,
                          motion_vel_scale=args.motion_vel_scale, motion_max_dt=args.motion_max_dt,
                          geometry_mode=args.geometry_mode, use_geometry=args.lambda_geo > 0,
                          use_motion=previous)
    # Resume checks every experiment choice except location/worker count/clean stop.
    ignored = {'manifest', 'out', 'init_checkpoint', 'resume', 'workers', 'stop_after_epoch'}
    signature = {k: v for k, v in vars(args).items() if k not in ignored}
    signature.update(world_size=world, snapshot_sha256=digest, steps_per_epoch_actual=steps_per_epoch)
    ckpt = torch.load(args.resume or args.init_checkpoint, map_location='cpu', weights_only=True)
    if ckpt.get('baseline_revision') != BASELINE_REVISION or ckpt['model_name'] != args.model:
        raise ValueError('Checkpoint architecture/revision mismatch')
    if ckpt['config_hash'] != manifest['config_hash'] or ckpt['window'] != args.window:
        raise ValueError('Checkpoint config/window mismatch; keep original data and window')
    base = build_model(args.model).to(device)
    base.load_state_dict(ckpt['model'] if args.resume else ckpt[args.init_weights], strict=True)
    ema = copy.deepcopy(base).eval()
    for parameter in ema.parameters(): parameter.requires_grad_(False)
    pair = PairForward(base, previous)
    model = DistributedDataParallel(pair, device_ids=[local] if device.type == 'cuda' else None) if world > 1 else pair
    optimizer = torch.optim.Adam(base.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    epoch_start = 0; global_step = 0; logs = []; best = float('inf')
    origin_epochs = (ckpt['origin_pretrain_epochs'] if args.resume else
                     ckpt.get('origin_pretrain_epochs', 0) + int(ckpt['epoch']) + 1)
    if args.resume:
        if ckpt.get('physics_revision') != PATCH_REVISION or ckpt['signature'] != signature:
            raise ValueError('Resume requires identical data, world size, model and training options (including total epochs)')
        ema.load_state_dict(ckpt['ema_model']); optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler']); global_step = ckpt['global_step']
        epoch_start = ckpt['epoch'] + 1; logs = ckpt['logs']; best = ckpt['best_score']
        restore_rng(ckpt['rng_per_rank'][rank], device)
    val_loader = physics_loader(val, args.batch_size, args.workers,
                               EvalSampler(val, rank, world) if world > 1 else None,
                               pin_memory=device.type == 'cuda')
    if not args.resume:
        initial = evaluate_physics(base, val_loader, device, previous, args.val_batches, **motion_options)
        if rank == 0:
            atomic_json(out/'initial_validation.json', initial)
            atomic_json(out/'run_config.json', dict(vars(args), signature=signature, origin_pretrain_epochs=origin_epochs,
                        batchnorm='frozen running statistics; affine parameters trainable',
                        motion_protocol='two causal prefixes; observed mutual-NN edges; GT IDs reject wrong training edges'))
            print(json.dumps({'initial_validation': initial}), flush=True)
            if initial['truth_velocity_over_40_axis_fraction']:
                print('WARNING: some true velocity axes exceed legacy +/-40 m/s; physics loss cannot remove this output bound.', flush=True)
    warmup = round(args.warmup_epochs * steps_per_epoch)
    motion_start = round(args.motion_start_epoch * steps_per_epoch)
    for epoch in range(epoch_start, args.epochs):
        if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch: break
        if sampler is not None: sampler.set_epoch(epoch)
        loader = physics_loader(train, args.batch_size, args.workers, sampler, True,
                                device.type == 'cuda', args.seed + epoch)
        model.train(); freeze_batchnorm(base)
        sums = torch.zeros((len(TERM_NAMES), 2), device=device, dtype=torch.float64)
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        lr_used = optimizer.param_groups[0]['lr']
        for step, batch in enumerate(loader):
            batch = tree_to(batch, device, non_blocking=True)
            if args.model == 'cnn': batch['inputs'] = prepare_micro_inputs(batch['inputs'])
            optimizer.zero_grad(set_to_none=True)
            current, old = model(batch['inputs'])
            terms = loss_terms(current, old, batch, **motion_options)
            geo_weight = weight_at(global_step, args.lambda_geo, warmup)
            mot_weight = weight_at(global_step, args.lambda_motion, warmup, motion_start)
            weights = (1., 1., .25, geo_weight, mot_weight)
            loss = sum(w * global_mean(terms[k]) for k, w in zip(TERM_NAMES, weights))
            finite = torch.isfinite(loss).int()
            if world > 1: dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not bool(finite): raise FloatingPointError('Non-finite loss on at least one rank')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(base.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for target, source in zip(ema.parameters(), base.parameters()): target.lerp_(source, args.ema_alpha)
                for target, source in zip(ema.buffers(), base.buffers()): target.copy_(source)
            sums += detached_terms(terms)
            totals += torch.stack((loss.detach().double(), grad_norm.detach().double(), loss.new_tensor(1).double()))
            global_step += 1
            if step + 1 >= steps_per_epoch: break
        scheduler.step(); reduce_tensor(sums); reduce_tensor(totals)
        raw_metrics = evaluate_physics(base, val_loader, device, previous, args.val_batches, **motion_options)
        ema_metrics = evaluate_physics(ema, val_loader, device, previous, args.val_batches, **motion_options)
        row = dict(epoch=epoch, finetune_epoch=epoch+1, total_epoch=origin_epochs+epoch+1,
                   global_step=global_step, lr=lr_used, lambda_geo=geo_weight, lambda_motion=mot_weight,
                   train_loss=float(totals[0]/totals[2]), grad_norm=float(totals[1]/totals[2]),
                   train_terms=term_report(sums), raw=raw_metrics, ema=ema_metrics)
        logs.append(row)
        states = [None for _ in range(world)]
        state = rng_state(device)
        if world > 1: dist.all_gather_object(states, state)
        else: states[0] = state
        if rank == 0:
            choices = [(m['all_true_position_rmse_m'], kind) for kind, m in (('model', raw_metrics), ('ema_model', ema_metrics))
                       if m['all_true_position_rmse_m'] is not None and m['point_recall'] >= args.min_recall]
            score, selected = min(choices) if choices else (float('inf'), 'model')
            improved = score < best
            if improved: best = score
            checkpoint = dict(model_name=args.model, window=args.window, model=base.state_dict(), ema_model=ema.state_dict(),
                              optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch,
                              global_step=global_step, origin_pretrain_epochs=origin_epochs, config_hash=manifest['config_hash'],
                              baseline_revision=BASELINE_REVISION, physics_revision=PATCH_REVISION, allow_no_micro=args.allow_no_micro,
                              signature=signature, rng_per_rank=states, best_score=best, logs=logs,
                              selected_weights=selected, objective='original_supervision_plus_geometry_motion')
            save_checkpoint(out/'last.pt', checkpoint)
            if improved: save_checkpoint(out/'best_position.pt', checkpoint)
            atomic_json(out/'training_log.json', logs); print(json.dumps(row), flush=True)
        del loader
    train.close(); val.close()
    if world > 1: dist.destroy_process_group()


if __name__ == '__main__':
    main()
