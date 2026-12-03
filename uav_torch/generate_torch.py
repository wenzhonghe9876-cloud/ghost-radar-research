"""Plan -> GPU/CPU shard producers -> atomic manifest. torchrun needs no CUDA in workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import torch
from config import Config,LEVELS,SCHEMA_VERSION,implementation_hash
from scene_torch import Scene
from radar_torch import generate_chunk
from tensor_utils import cat_chunks,tree_to
from dataset_torch import atomic_json,save_shard,make_manifest


def create_plan(out,levels,layouts,frames,seed,config,backend='pt',num_bs=None,num_targets=None,calibration=False):
    if layouts<3: raise ValueError('Need at least 3 layouts per requested scene; 20 recommended for balanced splits')
    if frames<1 or frames*config.dt>200: raise ValueError('frames must give an episode in (0,200] seconds')
    groups=[(level,layout) for level in levels for layout in range(layouts)]
    # Stratification for small runs, exact 70/15/15 when 20 layouts per scene.
    split_by_group={}; rng=torch.Generator().manual_seed(seed)
    for level in levels:
        perm=torch.randperm(layouts,generator=rng).tolist()
        ntrain=min(layouts-2,max(1,round(.7*layouts))); nval=min(layouts-ntrain-1,max(1,round(.15*layouts)))
        if calibration and nval<2: raise ValueError('Calibration needs >=2 validation layouts per scene; use --layouts 20')
        for i,layout in enumerate(perm):
            split='train' if i<ntrain else 'val' if i<ntrain+nval else 'test'
            if calibration and i==ntrain: split='calibration'
            split_by_group[(level,layout)]=split
    jobs=[]
    for group_id,(level,layout) in enumerate(groups):
        for trajectory in range(4):
            episode_id=group_id*4+trajectory
            jobs.append(dict(episode_id=episode_id,group_id=group_id,level=level,layout=layout,trajectory=trajectory,
                             split=split_by_group[(level,layout)],frames=frames,layout_seed=seed+group_id*1009,
                             episode_seed=seed+episode_id*100003,num_bs=num_bs,num_targets=num_targets))
    plan=dict(schema_version=SCHEMA_VERSION,config=config.to_dict(),config_hash=config.fingerprint(),implementation_hash=implementation_hash(),backend=backend,jobs=jobs)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists():
        if json.loads((out/'plan.json').read_text())!=plan: raise ValueError('Directory already contains a different plan; choose a new --out')
    else: atomic_json(out/'plan.json',plan)
    return plan


def run_producer(out,device='cpu',frame_chunk=8,shard_frames=128,compression='lzf',max_episodes=None):
    out=Path(out); plan=json.loads((out/'plan.json').read_text()); cfg=Config(**plan['config'])
    if plan.get('implementation_hash')!=implementation_hash(): raise ValueError('Generator source changed since planning; use a new output plan')
    if frame_chunk<1 or shard_frames<1: raise ValueError('chunk/shard sizes must be positive')
    rank=int(os.environ.get('RANK','0')); world=int(os.environ.get('WORLD_SIZE','1')); local=int(os.environ.get('LOCAL_RANK','0'))
    if device=='cuda': device=f'cuda:{local}'
    if str(device).startswith('cuda'): torch.cuda.set_device(torch.device(device))
    # Each rank owns disjoint episodes and separate shard files. No shared HDF5 writers.
    jobs=plan['jobs'][rank::world]; done=0
    with ThreadPoolExecutor(max_workers=1) as writer:
        for job in jobs:
            ready=out/'ready'/f"episode_{job['episode_id']:06d}.json"
            if ready.exists():
                record=json.loads(ready.read_text())
                if record['config_hash']!=plan['config_hash']: raise ValueError('Resume config mismatch')
                if not all((out/s['path']).is_file() for s in record['shards']): raise ValueError('Resume found missing shard')
                continue
            started=time.perf_counter()
            scene=Scene(job['level'],job['layout_seed'],job['episode_seed'],job['trajectory'],job['frames']*cfg.dt,
                        device,job['num_bs'],job['num_targets'],cfg)
            metadata=dict(job,scene=scene.metadata(),config_hash=plan['config_hash'],config=plan['config'])
            shards=[]; pending=None
            for shard_start in range(0,job['frames'],shard_frames):
                stop=min(job['frames'],shard_start+shard_frames); chunks=[]
                for start in range(shard_start,stop,frame_chunk):
                    gpu=generate_chunk(scene,start,min(frame_chunk,stop-start))
                    # One unavoidable D2H per generated chunk for disk; writer overlaps next GPU chunk.
                    chunks.append(tree_to(gpu,'cpu')); del gpu
                buffers=cat_chunks(chunks); del chunks
                relative=f"shards/episode_{job['episode_id']:06d}_{shard_start:08d}.{plan['backend']}"
                if pending is not None: pending.result()  # bounded one-writer queue; surfaces I/O errors
                pending=writer.submit(save_shard,out/relative,buffers,metadata,compression)
                shards.append(dict(path=relative,start=shard_start,frames=stop-shard_start))
            if pending is not None: pending.result()
            atomic_json(ready,dict(job,config_hash=plan['config_hash'],shards=shards,scene=scene.metadata()))
            done+=1
            print(f"rank={rank} episode={job['episode_id']} split={job['split']} frames={job['frames']} seconds={time.perf_counter()-started:.2f}",flush=True)
            if max_episodes is not None and done>=max_episodes: break
    if world==1:
        manifest=make_manifest(out,require_complete=False)
        atomic_json(out/'manifest.json',manifest)


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('plan'); p.add_argument('--out',required=True); p.add_argument('--levels',nargs='+',choices=list(LEVELS),default=list(LEVELS))
    p.add_argument('--layouts',type=int,default=20); p.add_argument('--frames',type=int,default=2000); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--backend',choices=['pt','h5'],default='pt'); p.add_argument('--mode',choices=['rd','if'],default='rd')
    p.add_argument('--range-bins',type=int,default=256); p.add_argument('--chirps',type=int,default=64); p.add_argument('--max-paths',type=int,default=12)
    p.add_argument('--bs',type=int,choices=[3,5,8,12]); p.add_argument('--targets',type=int); p.add_argument('--snr',type=float)
    p.add_argument('--calibration',action='store_true')
    p=sub.add_parser('run'); p.add_argument('--out',required=True); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--frame-chunk',type=int,default=8); p.add_argument('--shard-frames',type=int,default=128)
    p.add_argument('--compression',choices=['none','lzf','gzip'],default='lzf'); p.add_argument('--max-episodes',type=int)
    p.add_argument('--threads',type=int,default=4)
    p=sub.add_parser('merge'); p.add_argument('--out',required=True); p.add_argument('--allow-incomplete',action='store_true')
    args=parser.parse_args()
    if args.command=='plan':
        cfg=Config(mode=args.mode,range_bins=args.range_bins,n_chirps=args.chirps,max_paths=args.max_paths,snr_override=args.snr);cfg.validate()
        plan=create_plan(args.out,args.levels,args.layouts,args.frames,args.seed,cfg,args.backend,args.bs,args.targets,args.calibration)
        nframes=len(plan['jobs'])*args.frames
        # Upper-bound estimate using 12 stations, excludes path tables and optional filesystem overhead.
        size=nframes*12*(2*cfg.range_bins*cfg.n_chirps*4+150*150*3)
        print(json.dumps(dict(episodes=len(plan['jobs']),frames=nframes,rd_plus_compact_grid_upper_GiB=size/2**30,
                              config_hash=cfg.fingerprint()),indent=2))
    elif args.command=='run':
        torch.set_num_threads(args.threads)
        run_producer(args.out,args.device,args.frame_chunk,args.shard_frames,args.compression,args.max_episodes)
    else:
        manifest=make_manifest(args.out,not args.allow_incomplete); atomic_json(Path(args.out)/'manifest.json',manifest)
        print(f"Manifest: {len(manifest['episodes'])} episodes; complete={manifest['complete']}")

if __name__=='__main__': main()
