"""Shared Dataset training smoke/reference loop. Supports CPU, CUDA, DDP and producer-follow mode.
Both neural adapters use the same supervised objective, split, window and step budget.
No claim to implement the manual's four physics losses / three-stage research protocol.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler,Sampler
from dataset_torch import make_manifest,atomic_json
from dataset_fast import FastUAVDataset,fast_loader
from tensor_utils import tree_to
from evaluate import build_model,supervised_loss,resolve_model_name,require_micro_dataset,BASELINE_REVISION
from micro_doppler import prepare_micro_inputs
from evaluate_fast import evaluate_loader_fast


class EvalSampler(Sampler):
    """Disjoint evaluation indices; no DistributedSampler duplicate-padding bias."""
    def __init__(self,dataset,rank,world):self.n=len(dataset);self.rank=rank;self.world=world
    def __iter__(self):return iter(range(self.rank,self.n,self.world))
    def __len__(self):return len(range(self.rank,self.n,self.world))


def snapshot(args,rank,world):
    payload=[None]
    if rank==0:
        if not args.follow: payload[0]=json.loads(Path(args.manifest).read_text())
        else:
            deadline=time.monotonic()+args.wait_timeout
            while True:
                manifest=make_manifest(args.follow,require_complete=False)
                usable={split:sum(e['frames']>=args.window for e in manifest['episodes'] if e['split']==split) for split in ('train','val')}
                if min(usable.values())>=1:payload[0]=manifest;break
                if time.monotonic()>deadline:raise TimeoutError('Waiting for complete train and validation episodes timed out')
                time.sleep(1)
    if world>1:dist.broadcast_object_list(payload,src=0)
    return payload[0]


def main():
    p=argparse.ArgumentParser(description=__doc__);source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest');source.add_argument('--follow',help='producer output directory, refresh snapshot every epoch')
    p.add_argument('--model',choices=['cnn','pg','cnn_lstm_md','perception_nophysics'],default='cnn');p.add_argument('--out',default='runs/cnn')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--window',type=int,default=8)
    p.add_argument('--stride',type=int,default=8);p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps-per-epoch',type=int);p.add_argument('--val-batches',type=int);p.add_argument('--wait-timeout',type=int,default=600)
    p.add_argument('--allow-no-micro',action='store_true',help='Explicit fast-RD / missing-MD ablation')
    p.add_argument('--md-cache',help='Optional sidecar directory for CNN IF micro-Doppler features')
    args=p.parse_args();args.model=resolve_model_name(args.model)
    if args.epochs<1:p.error('--epochs must be positive')
    if args.md_cache and (args.follow or args.model!='cnn'):
        p.error('--md-cache requires a fixed --manifest and --model cnn')
    world=int(os.environ.get('WORLD_SIZE',1));rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0))
    device=torch.device(f'cuda:{local}' if args.device=='cuda' else args.device)
    if device.type=='cuda':torch.cuda.set_device(device)
    if world>1 and os.name=='nt' and device.type=='cuda':
        raise RuntimeError('Windows native CUDA DDP is not supported by this runner; use one GPU, or Linux/WSL2 for NCCL DDP')
    if world>1:dist.init_process_group('nccl' if device.type=='cuda' else 'gloo')
    torch.set_num_threads(2);torch.manual_seed(args.seed);out=Path(args.out)
    if (out/'last.pt').exists():raise FileExistsError('Choose a new output directory; this entry point does not resume')
    out.mkdir(parents=True,exist_ok=True)
    base=build_model(args.model).to(device);ema=copy.deepcopy(base).eval()
    for parameter in ema.parameters():parameter.requires_grad_(False)
    model=DistributedDataParallel(base,device_ids=[local] if device.type=='cuda' else None) if world>1 else base
    optimizer=torch.optim.Adam(base.parameters(),lr=args.lr);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs)
    logs=[];best_loss=float('inf');last_config=None;fixed_digest=None;run_start=time.perf_counter()
    for epoch in range(args.epochs):
        epoch_start=time.perf_counter()
        manifest=snapshot(args,rank,world)
        if last_config is not None and last_config!=manifest['config_hash']:raise ValueError('Producer config changed during training')
        last_config=manifest['config_hash'];digest=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        if not args.follow:
            if fixed_digest is not None and digest!=fixed_digest:
                raise ValueError('Static manifest changed while persistent dataset workers were active')
            fixed_digest=digest
        if rank==0:atomic_json(out/f'snapshot_{epoch:03d}.json',manifest)
        # JSON snapshots written under runs/ carry root in metadata; pass dict so root is respected.
        root=Path(manifest['root'])
        if not root.is_absolute() and args.manifest: root=Path(args.manifest).resolve().parent/root
        if not root.exists() and args.manifest: root=Path(args.manifest).resolve().parent
        if epoch==0 or args.follow:
            train=FastUAVDataset(manifest,root=root,split='train',window=args.window,stride=args.stride,md_cache=args.md_cache)
            val=FastUAVDataset(manifest,root=root,split='val',window=args.window,stride=args.stride,md_cache=args.md_cache)
            require_micro_dataset(train,args.allow_no_micro);require_micro_dataset(val,args.allow_no_micro)
            if len(train)<world or len(val)==0:raise ValueError('Insufficient train/val windows for requested world size')
            sampler=DistributedSampler(train,num_replicas=world,rank=rank,shuffle=True,seed=args.seed,drop_last=False) if world>1 else None
            loader=fast_loader(train,args.batch_size,args.workers,True,sampler,device.type=='cuda',seed=args.seed+epoch if args.follow else args.seed)
            val_loader=fast_loader(val,args.batch_size,args.workers,False,EvalSampler(val,rank,world) if world>1 else None,device.type=='cuda')
        if sampler is not None:sampler.set_epoch(epoch)
        model.train();sums=torch.zeros(2,device=device)
        for step,batch in enumerate(loader):
            batch=tree_to(batch,device,non_blocking=True)
            if args.model=='cnn':batch['inputs']=prepare_micro_inputs(batch['inputs'])
            optimizer.zero_grad(set_to_none=True)
            prediction=model(batch['inputs']);loss=supervised_loss(prediction,batch['targets'])
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(base.parameters(),5);optimizer.step()
            with torch.no_grad():
                for target,source in zip(ema.parameters(),base.parameters()):target.lerp_(source,.01)
                for target,source in zip(ema.buffers(),base.buffers()):target.copy_(source)
            sums+=torch.stack([loss.detach(),loss.new_tensor(1)])
            if args.steps_per_epoch and step+1>=args.steps_per_epoch:break
        if device.type=='cuda':torch.cuda.synchronize(device)
        train_seconds=time.perf_counter()-epoch_start
        scheduler.step()
        val_start=time.perf_counter()
        # Evaluate non-DDP EMA independently, then sum metrics; unequal val lengths cannot deadlock.
        metrics=evaluate_loader_fast(ema,val_loader,device,args.val_batches)
        if world>1:dist.all_reduce(sums);dist.all_reduce(metrics.values)
        if device.type=='cuda':torch.cuda.synchronize(device)
        validation_seconds=time.perf_counter()-val_start
        row=dict(train_wall_seconds=train_seconds,validation_wall_seconds=validation_seconds,
                 epoch_wall_seconds=time.perf_counter()-epoch_start,total_wall_seconds=time.perf_counter()-run_start,epoch=epoch,mean_train_loss=float(sums[0]/sums[1].clamp_min(1)),snapshot_sha256=digest,
                 windows_train=len(train),windows_val=len(val),world_size=world,steps_per_rank=int(sums[1])//world,
                 **metrics.compute())
        if rank==0:
            logs.append(row);atomic_json(out/'training_log.json',logs)
            ckpt=dict(model_name=args.model,window=args.window,model=base.state_dict(),ema_model=ema.state_dict(),
                      optimizer=optimizer.state_dict(),config_hash=last_config,snapshot_sha256=digest,epoch=epoch,baseline_revision=BASELINE_REVISION,allow_no_micro=args.allow_no_micro,
                      objective='Ldet_classification_position_velocity_only',md_cache_used=bool(args.md_cache))
            torch.save(ckpt,out/'last.pt');print(json.dumps(row),flush=True)
        if args.follow:
            train.close();val.close();del loader,val_loader
    if not args.follow:
        del loader,val_loader
        train.close();val.close()
    if device.type=='cuda':torch.cuda.synchronize(device)
    if rank==0:
        atomic_json(out/'wall_clock.json',dict(total_wall_seconds=time.perf_counter()-run_start,
                    scope='all epochs, validation and checkpoint writes; excludes model initialization and optional MD-cache build'))
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
