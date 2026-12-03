"""Verify optional sidecars against the online transform on representative windows."""
import argparse
import json
import torch
from dataset_torch import UAVDataset
from dataset_fast import FastUAVDataset
from dataset_fast import source_digest
from micro_doppler import prepare_micro_inputs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True);p.add_argument('--md-cache',required=True)
    p.add_argument('--split',choices=['train','val','test'],default='train')
    p.add_argument('--window',type=int,default=8);p.add_argument('--stride',type=int,default=8)
    p.add_argument('--samples',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--verify-source-hashes',action='store_true',help='Read all source shards to verify cache identity')
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    plain=UAVDataset(a.manifest,split=a.split,window=a.window,stride=a.stride)
    cached=FastUAVDataset(a.manifest,split=a.split,window=a.window,stride=a.stride,md_cache=a.md_cache)
    if a.verify_source_hashes:
        for episode in cached.episodes:
            for shard in episode['shards']:
                entry=cached._sidecars[shard['path']]
                if source_digest(cached.root/shard['path'])!=entry['source_sha256']:
                    raise ValueError(f'Source shard hash mismatch: {shard["path"]}')
    if len(plain)!=len(cached):raise AssertionError('Dataset length changed')
    count=min(len(plain),a.samples)
    if not count:raise ValueError('No windows in split')
    max_error=0.
    for i in torch.linspace(0,len(plain)-1,count).long().unique().tolist():
        original=plain[i];fast=cached[i]
        for key,value in original['targets'].items():
            torch.testing.assert_close(value,fast['targets'][key],rtol=0,atol=0)
        for key,value in original['inputs'].items():
            torch.testing.assert_close(value,fast['inputs'][key],rtol=0,atol=0)
        online=prepare_micro_inputs({key:value[None].to(a.device) for key,value in original['inputs'].items()})
        for key in ('md_spectrum','md_features','md_mask'):
            expected=online[key][0].cpu();actual=fast['inputs'][key]
            if key!='md_mask':
                max_error=max(max_error,float((expected-actual).abs().max()))
                torch.testing.assert_close(expected,actual,rtol=2e-3 if a.device=='cuda' else 1e-5,
                                           atol=2e-3 if a.device=='cuda' else 1e-5)
            else:torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    plain.close();cached.close()
    print(json.dumps({'status':'passed','sampled_windows':count,'max_abs_feature_difference':max_error}))


if __name__=='__main__':main()
