"""Read-only training adaptor: cached radar constants and optional MD sidecars.

No generator module is modified. Sidecars contain only observable features.
"""
import hashlib
import json
import os
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
import torch
from config import Config
from dataset_torch import UAVDataset, collate_uav, _pad
from torch.utils.data import DataLoader

MD_KEYS = ('md_spectrum', 'md_features', 'md_mask')


def source_digest(path, chunk=8*1024*1024):
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        while block:=stream.read(chunk):digest.update(block)
    return digest.hexdigest()


class FastUAVDataset(UAVDataset):
    def __init__(self,*args,md_cache=None,**kwargs):
        super().__init__(*args,**kwargs)
        cfg=Config(**self.radar_config)
        self._meta=torch.tensor([cfg.max_range,cfg.vmax,cfg.chirp,cfg.wavelength,
                                 float(cfg.mode=='if' and cfg.micro_doppler)],dtype=torch.float32)
        self._md_root=None
        self._sidecars={}
        self._opened=OrderedDict()
        if md_cache is not None:
            if self.memory:raise ValueError('MD cache requires disk-backed manifest')
            self._md_root=Path(md_cache).resolve()
            index=json.loads((self._md_root/'cache_index.json').read_text())
            if index['config_hash']!=cfg.fingerprint():raise ValueError('MD cache radar config mismatch')
            import micro_doppler
            algorithm=hashlib.sha256(Path(micro_doppler.__file__).read_bytes()).hexdigest()
            if index['algorithm_sha256']!=algorithm:raise ValueError('MD cache algorithm mismatch')
            for entry in index['shards']:
                self._sidecars[entry['source_path']]=entry
            for episode in self.episodes:
                for shard in episode['shards']:
                    relative=shard['path'];entry=self._sidecars.get(relative)
                    if entry is None or entry['frames']!=shard['frames']:
                        raise ValueError(f'Missing or stale MD sidecar: {relative}')
                    source=self.root/relative;stat=source.stat()
                    if stat.st_size!=entry['source_size'] or stat.st_mtime_ns!=entry['source_mtime_ns']:
                        raise ValueError(f'Source shard changed since MD cache creation: {relative}')
                    if not (self._md_root/entry['cache_path']).is_file():
                        raise FileNotFoundError(self._md_root/entry['cache_path'])

    def __getstate__(self):
        state=super().__getstate__();state['_opened']=OrderedDict();return state

    def close(self):
        super().close();self._opened.clear()

    def _read_md(self,episode,start,end):
        pieces={name:[] for name in MD_KEYS}
        for shard in episode['shards']:
            lo=max(start,shard['start']);hi=min(end,shard['start']+shard['frames'])
            if lo>=hi:continue
            entry=self._sidecars[shard['path']];path=str(self._md_root/entry['cache_path'])
            if path not in self._opened:
                sidecar=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
                if (sidecar['source_sha256']!=entry['source_sha256'] or
                    sidecar['algorithm_sha256']!=entry['algorithm_sha256']):
                    raise ValueError('MD sidecar metadata mismatch')
                self._opened[path]=sidecar['tensors']
                if len(self._opened)>self.max_open:self._opened.popitem(last=False)
            self._opened.move_to_end(path)
            a=lo-shard['start'];b=hi-shard['start']
            for name in MD_KEYS:pieces[name].append(self._opened[path][name][a:b])
        return {name:torch.cat(chunks,0) if len(chunks)>1 else chunks[0]
                for name,chunks in pieces.items()}

    def __getitem__(self,index):
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        e=bisect_right(self.ends,index);before=self.ends[e-1] if e else 0
        start=(index-before)*self.stride;end=start+self.window;episode=self.episodes[e]
        from dataset_torch import INPUT_KEYS,TARGET_KEYS
        inputs=self._frames(episode,start,end,INPUT_KEYS)
        inputs['rd_data']=inputs['rd_data'].float()
        inputs['point_cloud']=inputs['point_cloud'].float()
        inputs['phys_state']=inputs['phys_state'].float()
        targets={k:v[0] for k,v in self._frames(episode,end-1,end,TARGET_KEYS).items()}
        device=inputs['time'].device
        inputs['radar_meta']=self._meta.to(device=device).expand(self.window,5)
        if self._md_root is not None:
            inputs.update(self._read_md(episode,start,end))
        return dict(inputs=inputs,targets=targets,
                    episode_id=torch.tensor(episode['episode_id'],device=device),
                    group_id=torch.tensor(episode['group_id'],device=device))


def collate_fast(samples):
    if 'md_spectrum' not in samples[0]['inputs']:return collate_uav(samples)
    plain=[dict(s,inputs={k:v for k,v in s['inputs'].items() if k not in MD_KEYS}) for s in samples]
    batch=collate_uav(plain)
    B=batch['inputs']['point_mask'].shape[2];P=batch['inputs']['point_mask'].shape[3]
    for key in MD_KEYS:
        tensors=[]
        for sample in samples:
            value=sample['inputs'][key];shape=list(value.shape);shape[1]=B;shape[2]=P
            tensors.append(_pad(value,shape))
        batch['inputs'][key]=torch.stack(tensors)
    return batch


def fast_loader(dataset,batch_size=4,workers=0,shuffle=False,sampler=None,pin_memory=False,seed=42):
    if dataset.memory and dataset.episodes and dataset.episodes[0]['tensors']['rd_data'].is_cuda:
        if workers:raise ValueError('CUDA memory dataset requires workers=0')
        pin_memory=False
    args=dict(dataset=dataset,batch_size=batch_size,shuffle=shuffle if sampler is None else False,
              sampler=sampler,num_workers=workers,collate_fn=collate_fast,pin_memory=pin_memory,
              generator=torch.Generator().manual_seed(seed))
    if workers:args.update(multiprocessing_context='spawn',persistent_workers=True,prefetch_factor=2)
    return DataLoader(**args)


class FastPhysicsWindowDataset(FastUAVDataset):
    """Fast adapter with previous-frame training labels for motion loss."""
    def __init__(self,*args,with_previous=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.with_previous=with_previous
        if with_previous and self.window<2:raise ValueError('Motion requires window >= 2')

    def __getitem__(self,index):
        sample=super().__getitem__(index)
        if self.with_previous:
            if index<0:index+=len(self)
            e=bisect_right(self.ends,index);before=self.ends[e-1] if e else 0
            end=(index-before)*self.stride+self.window
            old=self._frames(self.episodes[e],end-2,end-1,('labels','label_mask'))
            sample['previous_targets']={k:v[0] for k,v in old.items()}
        return sample


def collate_fast_physics(samples):
    batch=collate_fast(samples)
    if 'previous_targets' in samples[0]:
        b,p=batch['targets']['labels'].shape[1:3]
        batch['previous_targets']={key:torch.stack([
            _pad(s['previous_targets'][key],(b,p,*s['previous_targets'][key].shape[2:]))
            for s in samples]) for key in ('labels','label_mask')}
    return batch


def fast_physics_loader(dataset,batch_size=4,workers=0,sampler=None,
                        shuffle=False,pin_memory=False,seed=42):
    if dataset.memory and dataset.episodes and dataset.episodes[0]['tensors']['rd_data'].is_cuda:
        if workers:raise ValueError('CUDA memory dataset requires workers=0')
        pin_memory=False
    args=dict(dataset=dataset,batch_size=batch_size,shuffle=shuffle if sampler is None else False,
              sampler=sampler,num_workers=workers,collate_fn=collate_fast_physics,
              pin_memory=pin_memory,generator=torch.Generator().manual_seed(seed))
    if workers:args.update(multiprocessing_context='spawn',persistent_workers=True,prefetch_factor=2)
    return DataLoader(**args)
