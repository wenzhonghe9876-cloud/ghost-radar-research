"""Shared original-metric evaluation with wall-clock time and honest online EKF cost."""
import argparse
import json
from pathlib import Path
import time
import torch
from baselines.traditional import TraditionalBaseline
from baselines.ekf_residual import EKFResidualNet
from dataset_fast import FastUAVDataset,fast_loader
from dataset_torch import atomic_json
from evaluate import build_model,Metrics,BASELINE_REVISION
from micro_doppler import prepare_micro_inputs
from tensor_utils import tree_to


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--model',choices=['traditional','cnn','pg','ekf_residual'],required=True)
    p.add_argument('--checkpoint');p.add_argument('--split',choices=['train','val','test'],default='test')
    p.add_argument('--window',type=int,required=True);p.add_argument('--stride',type=int,default=8)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--weights',choices=['model','ema_model'],default='ema_model')
    p.add_argument('--out',required=True);p.add_argument('--max-batches',type=int,help='Smoke tests only')
    a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    if a.model!='traditional' and not a.checkpoint:p.error('Neural model requires --checkpoint')
    if a.window<1 or a.stride<1:p.error('Invalid window/stride')
    device=torch.device(a.device);torch.set_num_threads(2)
    data=FastUAVDataset(a.manifest,split=a.split,window=a.window,stride=a.stride)
    if not len(data):raise ValueError('Empty evaluation split')
    loader=fast_loader(data,batch_size=1,workers=0,pin_memory=device.type=='cuda')
    manifest=json.loads(Path(a.manifest).read_text())
    if a.model!='traditional':
        ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        if (ckpt.get('baseline_revision')!=BASELINE_REVISION or ckpt['model_name']!=a.model or
            ckpt['window']!=a.window or ckpt['config_hash']!=manifest['config_hash']):
            raise ValueError('Checkpoint/model/window/data configuration mismatch')
        if a.model in ('cnn','pg'):net=build_model(a.model).to(device).eval()
        else:net=EKFResidualNet(history_frames=ckpt['history_frames']).to(device).eval()
        net.load_state_dict(ckpt[a.weights],strict=True)
    else:net=TraditionalBaseline().to(device).eval()
    prior_model=TraditionalBaseline().to(device).eval() if a.model=='ekf_residual' else None
    metrics=Metrics(device);extra=torch.zeros(3,device=device,dtype=torch.float64)
    times=[];count=0
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    sync();start=time.perf_counter()
    with torch.inference_mode():
        for i,batch in enumerate(loader):
            if a.max_batches is not None and i>=a.max_batches:break
            sync();begin=time.perf_counter()
            batch=tree_to(batch,device,non_blocking=True);inputs=batch['inputs']
            if prior_model is not None:
                prior=prior_model(inputs)
                inputs=dict(inputs,ekf_prior={k:prior[k] for k in
                           ('position','velocity','class_logits','mask','micro_probability')})
            if a.model=='cnn':inputs=prepare_micro_inputs(inputs)
            pred=net(inputs);metrics.update(pred,batch['targets'],inputs)
            labels=batch['targets']['labels'];real=pred['mask']&batch['targets']['label_mask']&(labels[...,0]==1)
            extra[0]+=((pred['position']-labels[...,7:10]).square().sum(-1)*real).sum()
            extra[1]+=((pred['velocity']-labels[...,10:13]).square().sum(-1)*real).sum()
            extra[2]+=real.sum()
            sync();times.append((time.perf_counter()-begin)*1000);count+=1
    sync();wall=time.perf_counter()-start
    if not count:raise ValueError('No measured windows')
    t=torch.tensor(times);report=metrics.compute()
    report.update(model=a.model,split=a.split,window=a.window,stride=a.stride,windows=count,
                  all_true_point_count=int(extra[2]),
                  all_true_position_rmse_m=float((extra[0]/extra[2]).sqrt()) if extra[2] else None,
                  all_true_velocity_rmse_mps=float((extra[1]/extra[2]).sqrt()) if extra[2] else None,
                  wall_clock_seconds=wall,windows_per_second=count/wall,
                  per_window_p50_ms=float(torch.quantile(t,.5)),per_window_p95_ms=float(torch.quantile(t,.95)),
                  scope='includes dataset iteration, H2D copy, MD, online EKF for traditional/new model, inference, metric updates; excludes model load',
                  prior_mode='online_no_cache' if a.model=='ekf_residual' else 'none',
                  limited_batches=a.max_batches)
    atomic_json(a.out,report);print(json.dumps(report,indent=2))
    data.close()


if __name__=='__main__':main()
