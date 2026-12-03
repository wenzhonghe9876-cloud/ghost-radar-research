"""Measure data loading and optional micro-Doppler preprocessing separately."""
import argparse
import json
import time
import torch
from dataset_fast import FastUAVDataset, fast_loader
from tensor_utils import tree_to
from micro_doppler import prepare_micro_inputs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    p.add_argument('--model',choices=['pg','cnn'],required=True)
    p.add_argument('--md-cache',help='Optional CNN micro-Doppler sidecar directory')
    p.add_argument('--split',choices=['train','val'],default='train')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--window',type=int,default=16)
    p.add_argument('--stride',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--batches',type=int,default=30)
    p.add_argument('--warmup',type=int,default=5)
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    device=torch.device(a.device)
    if a.md_cache and a.model!='cnn':p.error('--md-cache requires --model cnn')
    ds=FastUAVDataset(a.manifest,split=a.split,window=a.window,stride=a.stride,md_cache=a.md_cache)
    loader=fast_loader(ds,a.batch_size,a.workers,False,pin_memory=a.device=='cuda')
    def sync():
        if device.type=='cuda':torch.cuda.synchronize()
    read=[];transform=[];iterator=iter(loader);sync();stamp=time.perf_counter()
    with torch.no_grad():
        for i in range(a.warmup+a.batches):
            try:batch=next(iterator)
            except StopIteration:break
            batch=tree_to(batch,device,non_blocking=True);sync()
            loaded=time.perf_counter()
            if a.model=='cnn':prepare_micro_inputs(batch['inputs'])
            sync();finished=time.perf_counter()
            if i>=a.warmup:
                read.append((loaded-stamp)*1000)
                transform.append((finished-loaded)*1000)
            stamp=finished
    ds.close()
    if not read:raise ValueError('Not enough batches after warmup')
    def stats(v):
        t=torch.tensor(v);return {'mean_ms':float(t.mean()),'p95_ms':float(torch.quantile(t,.95))}
    print(json.dumps({'model':a.model,'md_cache_used':bool(a.md_cache),'batches':len(read),'read_and_transfer':stats(read),
                      'micro_preprocess':stats(transform),'scope':'no network forward/backward; dataloader prefetch can overlap'},indent=2))


if __name__=='__main__':main()
