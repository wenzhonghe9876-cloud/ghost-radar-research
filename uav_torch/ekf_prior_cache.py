"""Read-only window-prior cache. Original generator/shards and baseline stay unchanged."""
from bisect import bisect_right
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import torch
from dataset_fast import FastUAVDataset,collate_fast
from dataset_torch import _pad,atomic_json

PRIOR_KEYS=('position','velocity','class_logits','mask','micro_probability')


def code_hash():
    import baselines.traditional as traditional
    import micro_doppler
    digest=hashlib.sha256()
    for path in (traditional.__file__,micro_doppler.__file__):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def manifest_hash(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def source_stats(root,episode):
    return [[s['path'],(root/s['path']).stat().st_size,(root/s['path']).stat().st_mtime_ns]
            for s in episode['shards']]


class EKFPriorDataset(FastUAVDataset):
    def __init__(self,manifest,*,prior_cache,split='train',window=16,stride=8,history_frames=4):
        super().__init__(manifest,split=split,window=window,stride=stride)
        if not 1<=history_frames<=window:raise ValueError('Invalid history_frames')
        self.history_frames=history_frames
        self._prior_root=Path(prior_cache).resolve()
        index=json.loads((self._prior_root/'prior_index.json').read_text())
        data=json.loads(Path(manifest).read_text()) if not isinstance(manifest,dict) else manifest
        if (index['manifest_hash']!=manifest_hash(data) or index['code_hash']!=code_hash() or
            index['window']!=window or index['stride']!=stride):
            raise ValueError('EKF prior cache uses a different manifest/baseline/window/stride')
        self._prior_entries={int(x['episode_id']):x for x in index['episodes']}
        self._prior_open=OrderedDict()
        for episode,count in zip(self.episodes,self.counts):
            if not count:continue
            entry=self._prior_entries.get(episode['episode_id'])
            if entry is None or entry['windows']!=count:
                raise ValueError(f'Missing EKF priors for episode {episode["episode_id"]}')
            if entry['source_stats']!=source_stats(self.root,episode):
                raise ValueError('Source data changed after EKF prior generation')
            if not (self._prior_root/entry['file']).is_file():raise FileNotFoundError(entry['file'])

    def __getstate__(self):
        state=super().__getstate__();state['_prior_open']=OrderedDict();return state

    def close(self):
        super().close();self._prior_open.clear()

    def __getitem__(self,index):
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        e=bisect_right(self.ends,index);before=self.ends[e-1] if e else 0
        episode=self.episodes[e];slot=index-before;entry=self._prior_entries[episode['episode_id']]
        end=slot*self.stride+self.window
        # EKF cache was built using the full causal window. The trainable network
        # only reads the final K RD frames and final-frame point/state metadata.
        history=self._frames(episode,end-self.history_frames,end,('rd_data','bs_mask'))
        current=self._frames(episode,end-1,end,
                             ('point_cloud','point_mask','phys_state','bs_positions','time','frame_id'))
        inputs=dict(history,**current)
        inputs['rd_data']=inputs['rd_data'].float()
        inputs['point_cloud']=inputs['point_cloud'].float()
        inputs['phys_state']=inputs['phys_state'].float()
        inputs['radar_meta']=self._meta.expand(1,5)
        from dataset_torch import TARGET_KEYS
        targets={k:v[0] for k,v in self._frames(episode,end-1,end,TARGET_KEYS).items()}
        path=str(self._prior_root/entry['file'])
        if path not in self._prior_open:
            payload=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
            if payload['manifest_hash']!=entry['manifest_hash'] or payload['code_hash']!=entry['code_hash']:
                raise ValueError('EKF prior sidecar metadata mismatch')
            self._prior_open[path]=payload['tensors']
            if len(self._prior_open)>self.max_open:self._prior_open.popitem(last=False)
        self._prior_open.move_to_end(path)
        inputs['ekf_prior']={k:self._prior_open[path][k][slot] for k in PRIOR_KEYS}
        return dict(inputs=inputs,targets=targets,episode_id=torch.tensor(episode['episode_id']),
                    group_id=torch.tensor(episode['group_id']))


def collate_ekf(samples):
    from dataset_fast import collate_fast
    plain=[dict(s,inputs={k:v for k,v in s['inputs'].items() if k!='ekf_prior'}) for s in samples]
    batch=collate_fast(plain)
    b=batch['inputs']['point_mask'].shape[2];p=batch['inputs']['point_mask'].shape[3]
    batch['inputs']['ekf_prior']={}
    for key in PRIOR_KEYS:
        values=[]
        for sample in samples:
            value=sample['inputs']['ekf_prior'][key]
            values.append(_pad(value,(b,p,*value.shape[2:])))
        batch['inputs']['ekf_prior'][key]=torch.stack(values)
    return batch


def ekf_loader(dataset,batch_size=4,workers=0,shuffle=False,pin_memory=False,seed=42):
    from torch.utils.data import DataLoader
    options=dict(dataset=dataset,batch_size=batch_size,shuffle=shuffle,num_workers=workers,
                 collate_fn=collate_ekf,pin_memory=pin_memory,
                 generator=torch.Generator().manual_seed(seed))
    if workers:options.update(multiprocessing_context='spawn',persistent_workers=True,prefetch_factor=2)
    return DataLoader(**options)
