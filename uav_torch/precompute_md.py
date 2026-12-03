"""Precompute observable per-frame micro-Doppler sidecars; never rewrite source shards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import torch
from config import Config
from dataset_torch import read_h5_tensor,atomic_json
from dataset_fast import source_digest
from micro_doppler import prepare_micro_inputs
import micro_doppler

READ_KEYS=('rd_data','point_cloud','point_mask','bs_mask')
MD_KEYS=('md_spectrum','md_features','md_mask')


def build(manifest_path,out,device='cpu',frames=8):
    if frames<1:raise ValueError('frames must be positive')
    manifest_path=Path(manifest_path).resolve();manifest=json.loads(manifest_path.read_text())
    cfg=Config(**manifest['config']);root=Path(manifest['root'])
    if not root.is_absolute():root=manifest_path.parent/root
    if not root.exists():root=manifest_path.parent
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    algorithm=hashlib.sha256(Path(micro_doppler.__file__).read_bytes()).hexdigest()
    meta=torch.tensor([cfg.max_range,cfg.vmax,cfg.chirp,cfg.wavelength,
                       float(cfg.mode=='if' and cfg.micro_doppler)],dtype=torch.float32)
    if cfg.mode!='if' or not cfg.micro_doppler or cfg.n_chirps<16:
        raise ValueError('MD sidecar needs IF data with rotor modulation and >=16 chirps')
    entries=[];seen=set()
    for episode in manifest['episodes']:
        for shard in episode['shards']:
            relative=shard['path']
            if relative in seen:continue
            seen.add(relative)
            source=root/relative;stat=source.stat();sha=source_digest(source)
            cache_name=f"md_{hashlib.sha256(relative.encode()).hexdigest()[:16]}_{sha[:12]}_{algorithm[:12]}.pt"
            destination=out/cache_name
            if destination.exists():
                existing=torch.load(destination,map_location='cpu',mmap=True,weights_only=True)
                if (existing['source_sha256']!=sha or existing['algorithm_sha256']!=algorithm or
                    len(existing['tensors']['md_mask'])!=shard['frames']):
                    raise ValueError(f'Existing MD sidecar has conflicting metadata: {destination}')
            else:
                tensors={key:[] for key in MD_KEYS}
                if source.suffix=='.h5':
                    import h5py
                    handle=h5py.File(source,'r')
                else:handle=torch.load(source,map_location='cpu',mmap=True,weights_only=True)
                try:
                    for start in range(0,shard['frames'],frames):
                        end=min(start+frames,shard['frames'])
                        raw={key:(read_h5_tensor(handle,key,start,end) if source.suffix=='.h5' else handle[key][start:end])
                             for key in READ_KEYS}
                        raw['radar_meta']=meta.expand(end-start,5)
                        inputs={key:value[None].to(device) for key,value in raw.items()}
                        with torch.no_grad():result=prepare_micro_inputs(inputs)
                        for key in MD_KEYS:tensors[key].append(result[key][0].cpu().contiguous())
                    payload=dict(source_sha256=sha,algorithm_sha256=algorithm,
                                 tensors={key:torch.cat(chunks,0) for key,chunks in tensors.items()})
                    temporary=destination.with_suffix('.tmp');torch.save(payload,temporary);os.replace(temporary,destination)
                finally:
                    if source.suffix=='.h5':handle.close()
            new_stat=source.stat()
            if new_stat.st_size!=stat.st_size or new_stat.st_mtime_ns!=stat.st_mtime_ns:
                raise RuntimeError(f'Source changed during preprocessing: {source}')
            entry=dict(source_path=relative,source_size=stat.st_size,source_mtime_ns=stat.st_mtime_ns,
                       source_sha256=sha,algorithm_sha256=algorithm,frames=shard['frames'],cache_path=cache_name)
            entries.append(entry)
            print(f'{len(entries)} {relative} -> {cache_name}',flush=True)
    atomic_json(out/'cache_index.json',dict(schema='md-sidecar-v1',config_hash=cfg.fingerprint(),
                                             algorithm_sha256=algorithm,shards=entries))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--frames-per-batch',type=int,default=8)
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    build(a.manifest,a.out,a.device,a.frames_per_batch)


if __name__=='__main__':main()
