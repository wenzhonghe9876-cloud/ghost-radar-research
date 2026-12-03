"""One Dataset for in-memory tensors, torch shards and HDF5 shards.
Only this module uses tensor.numpy(), exclusively at the HDF5 storage boundary.
"""
from bisect import bisect_right
from collections import OrderedDict
import json
import os
from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader,get_worker_info
from config import Config,SCHEMA_VERSION,POINT_FIELDS,LABEL_FIELDS,PHYS_FIELDS

INPUT_KEYS=('rd_data','point_cloud','point_mask','phys_state','bs_positions','bs_mask','time','frame_id')
TARGET_KEYS=('labels','label_mask','grid_labels','grid_owner','truth_state','target_mask')
TORCH_DTYPES={'float32':torch.float32,'float16':torch.float16,'float64':torch.float64,'int64':torch.int64,
              'int32':torch.int32,'int16':torch.int16,'uint8':torch.uint8,'bool':torch.bool}


def atomic_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(temp,path)


def save_shard(path,tensors,metadata,compression='lzf'):
    """Caller gives CPU tensors. Publish only fully closed files by atomic rename."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix(path.suffix+'.tmp')
    if any(t.device.type!='cpu' for t in tensors.values()): raise ValueError('Writer accepts CPU buffers only')
    if path.suffix=='.pt': torch.save(tensors,temp)
    elif path.suffix=='.h5':
        import h5py
        with h5py.File(temp,'w') as h:
            h.attrs['schema_version']=SCHEMA_VERSION; h.attrs['metadata']=json.dumps(metadata)
            h.attrs['point_fields']=json.dumps(POINT_FIELDS); h.attrs['label_fields']=json.dumps(LABEL_FIELDS); h.attrs['phys_fields']=json.dumps(PHYS_FIELDS)
            for name,tensor in tensors.items():
                view=tensor.detach().contiguous().numpy()  # ZERO-COPY CPU view, HDF5 boundary only
                chunks=(min(8,len(tensor)),*tensor.shape[1:])
                if tensor.ndim>=4: chunks=(1,1,*tensor.shape[2:])
                h.create_dataset(name,data=view,chunks=chunks,compression=None if compression=='none' else compression)
            h.flush()
    else: raise ValueError('shards must have .pt or .h5 extension')
    os.replace(temp,path)


def read_h5_tensor(handle,key,start,end):
    ds=handle[key]; buffer=torch.empty((end-start,*ds.shape[1:]),dtype=TORCH_DTYPES[str(ds.dtype)])
    # h5py writes directly into tensor-owned CPU memory; no intermediate numpy allocation.
    ds.read_direct(buffer.numpy(),source_sel=(slice(start,end),)+(slice(None),)*(ds.ndim-1))
    return buffer


def make_manifest(root,require_complete=True):
    """Snapshot only complete episodes. DDP rank 0 broadcasts this immutable snapshot."""
    root=Path(root).resolve(); config=json.loads((root/'plan.json').read_text())
    entries=[json.loads(p.read_text()) for p in sorted((root/'ready').glob('*.json'))]
    plan={job['episode_id']:job for job in config['jobs']}
    seen=set()
    for entry in entries:
        eid=entry['episode_id']
        if eid in seen or eid not in plan: raise ValueError(f'Duplicate/unplanned episode {eid}')
        seen.add(eid)
        job=plan[eid]
        if any(entry[k]!=job[k] for k in ('split','group_id','frames')) or entry['config_hash']!=config['config_hash']:
            raise ValueError(f'Episode {eid} does not match plan')
        cursor=0
        for shard in entry['shards']:
            if shard['start']!=cursor or not (root/shard['path']).is_file(): raise ValueError('Missing/discontinuous shard')
            cursor+=shard['frames']
        if cursor!=entry['frames']: raise ValueError('Incomplete episode')
    if require_complete and len(entries)!=len(plan): raise ValueError(f'{len(entries)}/{len(plan)} complete episodes; generation still running')
    return dict(schema_version=SCHEMA_VERSION,root=str(root),config=config['config'],config_hash=config['config_hash'],episodes=entries,
                complete=len(entries)==len(plan),expected_episodes=len(plan),implementation_hash=config.get('implementation_hash'))


class UAVDataset(Dataset):
    """Identical outputs across backends. Targets are separated from model inputs.

    memory: list of {episode_id, group_id, split, tensors} mappings, all tensors on one device.
    manifest: JSON path or manifest dictionary (root directory can be overridden).
    Windows span adjacent shards of ONE episode; never cross episodes/splits.
    """
    def __init__(self,manifest=None,*,memory=None,split='train',window=16,stride=1,root=None,max_open=4,radar_config=None):
        if (manifest is None)==(memory is None): raise ValueError('Provide exactly one backend')
        if window<1 or stride<1: raise ValueError('window/stride must be positive')
        self.window=window; self.stride=stride; self.split=split; self.max_open=max_open
        self.cache=OrderedDict(); self.pid=os.getpid(); self.memory=memory is not None
        if memory is not None:
            self.episodes=[dict(e,frames=len(e['tensors']['frame_id'])) for e in memory if e['split']==split]; self.root=None
            self.radar_config=radar_config or Config().to_dict()
        else:
            source=Path(manifest) if not isinstance(manifest,dict) else None
            data=json.loads(source.read_text()) if source else manifest
            if data['schema_version']!=SCHEMA_VERSION: raise ValueError('Incompatible dataset schema')
            self.root=Path(root) if root else Path(data['root'])
            if not self.root.is_absolute() and source is not None: self.root=source.parent/self.root
            if root is None and source is not None and not self.root.exists(): self.root=source.parent
            self.episodes=[e for e in data['episodes'] if e['split']==split]
            self.radar_config=data.get('config',Config().to_dict())
        self.counts=[max(0,(e['frames']-window)//stride+1) for e in self.episodes]
        self.ends=[]; total=0
        for n in self.counts: total+=n; self.ends.append(total)
        self.total=total
    def __len__(self): return self.total
    def __getstate__(self):
        state=self.__dict__.copy(); state['cache']=OrderedDict(); state['pid']=None; return state
    def close(self):
        for obj in self.cache.values():
            if hasattr(obj,'close'): obj.close()
        self.cache.clear()
    def _open(self,path):
        if self.pid!=os.getpid(): self.close(); self.pid=os.getpid()
        key=str(path)
        if key in self.cache: self.cache.move_to_end(key); return self.cache[key]
        if path.suffix=='.h5':
            import h5py
            obj=h5py.File(path,'r',rdcc_nbytes=16*1024*1024)
        else: obj=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        self.cache[key]=obj
        while len(self.cache)>self.max_open:
            _,old=self.cache.popitem(last=False)
            if hasattr(old,'close'): old.close()
        return obj
    def _frames(self,episode,start,end,keys):
        if self.memory:
            tensors=episode['tensors']
            if get_worker_info() is not None and tensors['rd_data'].is_cuda:
                raise RuntimeError('CUDA-memory dataset requires num_workers=0')
            return {k:tensors[k][start:end] for k in keys}
        pieces={k:[] for k in keys}
        for shard in episode['shards']:
            lo=max(start,shard['start']); hi=min(end,shard['start']+shard['frames'])
            if lo>=hi: continue
            path=self.root/shard['path']; h=self._open(path); a=lo-shard['start']; b=hi-shard['start']
            for key in keys:
                pieces[key].append(read_h5_tensor(h,key,a,b) if path.suffix=='.h5' else h[key][a:b])
        return {k:torch.cat(v,0) if len(v)>1 else v[0] for k,v in pieces.items()}
    def __getitem__(self,index):
        if index<0: index+=len(self)
        if not 0<=index<len(self): raise IndexError(index)
        e=bisect_right(self.ends,index); before=self.ends[e-1] if e else 0
        start=(index-before)*self.stride; end=start+self.window; episode=self.episodes[e]
        inputs=self._frames(episode,start,end,INPUT_KEYS)
        # Shared fixed SI scaling; no fitting to validation/test data.
        inputs['rd_data']=inputs['rd_data'].float()
        inputs['point_cloud']=inputs['point_cloud'].float()
        inputs['phys_state']=inputs['phys_state'].float()
        targets={k:v[0] for k,v in self._frames(episode,end-1,end,TARGET_KEYS).items()}
        device=inputs['time'].device
        cfg=Config(**self.radar_config)
        inputs['radar_meta']=torch.tensor([cfg.max_range,cfg.vmax,cfg.chirp,cfg.wavelength,
            float(cfg.mode=='if' and cfg.micro_doppler)],device=device,dtype=torch.float32).expand(self.window,5).clone()
        return dict(inputs=inputs,targets=targets,episode_id=torch.tensor(episode['episode_id'],device=device),
                    group_id=torch.tensor(episode['group_id'],device=device))


def _pad(tensor,shape,fill=0):
    out=tensor.new_full(shape,fill); out[tuple(slice(0,n) for n in tensor.shape)]=tensor; return out


def collate_uav(samples):
    """Pad variable B, P, K within a batch; masks are the only validity source."""
    B=max(s['inputs']['bs_mask'].shape[1] for s in samples)
    P=max(s['inputs']['point_mask'].shape[2] for s in samples)
    K=max(s['targets']['target_mask'].shape[0] for s in samples)
    result={'inputs':{},'targets':{}}
    for section in result:
        for key in samples[0][section]:
            values=[]
            for sample in samples:
                t=sample[section][key]; shape=list(t.shape)
                if section=='inputs':
                    if key not in ('time','frame_id','radar_meta'): shape[1]=B
                    if key in ('point_cloud','point_mask'): shape[2]=P
                else:
                    if key in ('truth_state','target_mask'): shape[0]=K
                    else: shape[0]=B
                    if key in ('labels','label_mask'): shape[1]=P
                values.append(_pad(t,shape,-1 if key=='grid_owner' else 0))
            result[section][key]=torch.stack(values)
    for key in ('episode_id','group_id'): result[key]=torch.stack([s[key] for s in samples])
    return result


def make_loader(dataset,batch_size=4,workers=0,shuffle=False,sampler=None,pin_memory=False,seed=42):
    if dataset.memory and dataset.episodes and dataset.episodes[0]['tensors']['rd_data'].is_cuda:
        if workers: raise ValueError('CUDA memory backend requires workers=0')
        pin_memory=False
    args=dict(dataset=dataset,batch_size=batch_size,shuffle=shuffle if sampler is None else False,
              sampler=sampler,num_workers=workers,collate_fn=collate_uav,pin_memory=pin_memory,generator=torch.Generator().manual_seed(seed))
    if workers: args.update(multiprocessing_context='spawn',persistent_workers=True,prefetch_factor=2)
    return DataLoader(**args)


def expand_grid_targets(targets):
    """Optional tensor-only reconstruction of grid IDs, velocity, one-hot occupancy."""
    owner=targets['grid_owner'].long(); shape=owner.shape; labels=targets['labels']; P=labels.shape[-2]
    prefix=labels.shape[:-2]
    idx=owner.clamp_min(0).reshape(*prefix,-1)
    ids=labels[...,1].gather(-1,idx).reshape(shape).long()
    vel=labels[...,19:22].gather(-2,idx[...,None].expand(*idx.shape,3)).reshape(*shape,3)
    return dict(target_id=torch.where(owner>=0,ids,-1),velocity=vel*(owner>=0)[...,None],
                occupancy=torch.nn.functional.one_hot(targets['grid_labels'].long(),4).float())
