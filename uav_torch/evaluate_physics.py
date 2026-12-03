"""Evaluate original or physics-finetuned weights with original + diagnostic metrics."""
import argparse
import os
import torch
import torch.distributed as dist
from dataset_physics import PhysicsWindowDataset, physics_loader
from dataset_torch import atomic_json
from evaluate import build_model, require_micro_dataset, BASELINE_REVISION
from physics_runtime import evaluate_physics
from train import EvalSampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True); p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    p.add_argument('--weights', choices=['auto', 'model', 'ema_model'], default='auto')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--stride', type=int, default=8); p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=0); p.add_argument('--max-batches', type=int)
    p.add_argument('--motion', action='store_true', help='Also diagnose two-prefix motion consistency')
    args = p.parse_args()
    if min(args.stride, args.batch_size) < 1 or args.workers < 0: p.error('Invalid data loader arguments')
    if args.max_batches is not None and args.max_batches < 1: p.error('max-batches must be positive')
    world = int(os.environ.get('WORLD_SIZE', 1)); rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    device = torch.device(f'cuda:{local}' if args.device == 'cuda' else 'cpu')
    if device.type == 'cuda': torch.cuda.set_device(device)
    if world > 1:
        if os.name == 'nt' and device.type == 'cuda': raise RuntimeError('CUDA DDP requires Linux/WSL2')
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    torch.set_num_threads(2)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if ckpt.get('baseline_revision') != BASELINE_REVISION: raise ValueError('Architecture revision mismatch')
    config = ckpt.get('signature', {})
    motion = args.motion or config.get('lambda_motion', 0) > 0
    dataset = PhysicsWindowDataset(args.manifest, split=args.split, window=ckpt['window'],
                                    stride=args.stride, with_previous=motion)
    from config import Config
    if Config(**dataset.radar_config).fingerprint() != ckpt['config_hash']:
        raise ValueError('Checkpoint/data radar configuration mismatch')
    require_micro_dataset(dataset, ckpt.get('allow_no_micro', False))
    if not len(dataset): raise ValueError('Empty split')
    loader = physics_loader(dataset, args.batch_size, args.workers,
                            EvalSampler(dataset, rank, world) if world > 1 else None,
                            pin_memory=device.type == 'cuda')
    weights = ckpt.get('selected_weights', 'ema_model') if args.weights == 'auto' else args.weights
    model = build_model(ckpt['model_name']).to(device); model.load_state_dict(ckpt[weights], strict=True)
    options = {name: config.get(name, value) for name, value in
               dict(motion_gate=10., motion_pos_scale=1., motion_vel_scale=5., motion_max_dt=.2).items()}
    result = evaluate_physics(model, loader, device, motion, args.max_batches, **options)
    result.update(model=ckpt['model_name'], weights=weights, split=args.split, window=ckpt['window'],
                  stride=args.stride, max_batches_per_rank=args.max_batches, world_size=world,
                  warning='Candidate/per-station grid metrics, not object AP/MOTA; GT masks used ONLY for metrics/loss diagnostics.')
    if rank == 0: atomic_json(args.out, result); print(result)
    dataset.close()
    if world > 1: dist.destroy_process_group()


if __name__ == '__main__':
    main()
