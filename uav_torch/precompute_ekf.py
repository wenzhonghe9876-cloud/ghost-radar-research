"""Create per-window EKF priors from observations only; original shards are read-only."""
import argparse
import json
import os
import time
from pathlib import Path
import torch
from baselines.traditional import TraditionalBaseline
from dataset_fast import FastUAVDataset,collate_fast
from dataset_torch import atomic_json
from ekf_prior_cache import PRIOR_KEYS,code_hash,manifest_hash,source_stats
from tensor_utils import tree_to


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    p.add_argument('--window',type=int,required=True);p.add_argument('--stride',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--md-cache',help='Optional validated micro-Doppler sidecar')
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    if a.window<1 or a.stride<1:p.error('window and stride must be positive')
    torch.set_num_threads(2)
    device=torch.device(a.device);model=TraditionalBaseline().to(device).eval()
    data=json.loads(Path(a.manifest).read_text());digest=manifest_hash(data);revision=code_hash()
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    entries=[];started=time.perf_counter()
    with torch.inference_mode():
        for split in ('train','val','test','calibration'):
            dataset=FastUAVDataset(a.manifest,split=split,window=a.window,stride=a.stride,md_cache=a.md_cache)
            for episode_index,(episode,count) in enumerate(zip(dataset.episodes,dataset.counts)):
                if count==0:continue
                eid=episode['episode_id'];path=out/f'episode_{eid:06d}.pt'
                stats=source_stats(dataset.root,episode)
                if path.exists():
                    payload=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
                    if (payload['manifest_hash']!=digest or payload['code_hash']!=revision or
                        payload['window']!=a.window or payload['stride']!=a.stride or
                        payload['source_stats']!=stats or len(payload['tensors']['mask'])!=count):
                        raise ValueError(f'Existing prior file is stale: {path}; select a new cache directory')
                else:
                    rows={k:[] for k in PRIOR_KEYS}
                    before=dataset.ends[episode_index-1] if episode_index else 0
                    for j in range(count):
                        batch=collate_fast([dataset[before+j]])
                        inputs=tree_to(batch['inputs'],device)
                        prior=model(inputs)
                        for key in PRIOR_KEYS:rows[key].append(prior[key][0].detach().cpu())
                        if (j+1)%100==0:print(f'{split} episode={eid} windows={j+1}/{count}',flush=True)
                    tensors={k:torch.stack(v).contiguous() for k,v in rows.items()}
                    payload=dict(manifest_hash=digest,code_hash=revision,window=a.window,stride=a.stride,
                                 source_stats=stats,tensors=tensors)
                    temp=path.with_suffix('.tmp');torch.save(payload,temp);os.replace(temp,path)
                entries.append(dict(episode_id=eid,split=split,windows=count,file=path.name,
                                    source_stats=stats,manifest_hash=digest,code_hash=revision))
                print(f'{split} episode={eid} windows={count}',flush=True)
            dataset.close()
    atomic_json(out/'prior_index.json',dict(schema='ekf-prior-v1',manifest_hash=digest,code_hash=revision,
                                            window=a.window,stride=a.stride,episodes=entries,
                                            build_wall_seconds=time.perf_counter()-started))
    print(f'Finished {len(entries)} episodes in {time.perf_counter()-started:.1f}s')


if __name__=='__main__':main()
