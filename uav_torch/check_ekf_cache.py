"""Compare cached priors with fresh traditional inference and verify zero residual."""
import argparse
import json
import torch
from baselines.traditional import TraditionalBaseline
from baselines.ekf_residual import EKFResidualNet
from dataset_fast import FastUAVDataset,collate_fast
from ekf_prior_cache import EKFPriorDataset,collate_ekf,PRIOR_KEYS
from tensor_utils import tree_to


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--prior-cache',required=True)
    p.add_argument('--window',type=int,required=True);p.add_argument('--stride',type=int,default=8)
    p.add_argument('--split',choices=['train','val','test'],default='train')
    p.add_argument('--samples',type=int,default=4);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    device=torch.device(a.device);torch.set_num_threads(2)
    original=FastUAVDataset(a.manifest,split=a.split,window=a.window,stride=a.stride)
    cached=EKFPriorDataset(a.manifest,prior_cache=a.prior_cache,split=a.split,window=a.window,stride=a.stride)
    if len(original)!=len(cached) or not len(original):raise ValueError('Dataset mismatch or empty split')
    ekf=TraditionalBaseline().to(device).eval();net=EKFResidualNet().to(device).eval()
    checked=0
    with torch.inference_mode():
        for i in torch.linspace(0,len(original)-1,min(len(original),a.samples)).long().unique().tolist():
            raw=tree_to(collate_fast([original[i]])['inputs'],device)
            fresh=ekf(raw)
            saved=tree_to(collate_ekf([cached[i]])['inputs'],device)
            for key in PRIOR_KEYS:
                torch.testing.assert_close(fresh[key],saved['ekf_prior'][key],rtol=2e-3,atol=2e-3)
            predicted=net(saved)
            for key in ('position','velocity','class_logits'):
                torch.testing.assert_close(predicted[key],saved['ekf_prior'][key],rtol=0,atol=0)
            checked+=1
    original.close();cached.close()
    print(json.dumps({'status':'passed','windows':checked,'initial_residual':'exactly_zero'}))


if __name__=='__main__':main()
