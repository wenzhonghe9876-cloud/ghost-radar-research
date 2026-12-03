"""Train a compact EKF-state residual model on original shards and read-only priors."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time
import torch
from baselines.ekf_residual import EKFResidualNet
from dataset_torch import atomic_json
from ekf_prior_cache import EKFPriorDataset,ekf_loader
from evaluate import Metrics,supervised_loss,BASELINE_REVISION
from physics_losses import geometry_term,soft_geometry_term
from tensor_utils import tree_to


def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


@torch.no_grad()
def validate(model,loader,device):
    model.eval();metrics=Metrics(device)
    # predicted position/velocity SSE, observed position SSE, EKF position/velocity SSE,
    # correction sum, number of true candidates.
    extra=torch.zeros(7,device=device,dtype=torch.float64)
    for batch in loader:
        batch=tree_to(batch,device,non_blocking=True)
        pred=model(batch['inputs']);targets=batch['targets'];inp=batch['inputs']
        metrics.update(pred,targets,inp)
        real=pred['mask']&targets['label_mask']&(targets['labels'][...,0]==1)
        truth=targets['labels'];prior=inp['ekf_prior'];pc=inp['point_cloud'][:,-1]
        extra[0]+=(((pred['position']-truth[...,7:10]).square().sum(-1))*real).sum()
        extra[1]+=(((pred['velocity']-truth[...,10:13]).square().sum(-1))*real).sum()
        extra[2]+=(((pc[...,:3]-truth[...,7:10]).square().sum(-1))*real).sum()
        extra[3]+=(((prior['position']-truth[...,7:10]).square().sum(-1))*real).sum()
        extra[4]+=(((prior['velocity']-truth[...,10:13]).square().sum(-1))*real).sum()
        extra[5]+=((pred['position']-prior['position']).norm(dim=-1)*real).sum()
        extra[6]+=real.sum()
    report=metrics.compute();count=extra[6]
    for key,index in (('all_true_position_rmse_m',0),('all_true_velocity_rmse_mps',1),
                      ('measurement_position_rmse_m',2),('ekf_prior_position_rmse_m',3),
                      ('ekf_prior_velocity_rmse_mps',4)):
        report[key]=float((extra[index]/count).sqrt()) if count>0 else None
    report['mean_ekf_correction_m']=float(extra[5]/count) if count>0 else None
    report['all_true_point_count']=int(count)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--prior-cache',required=True);p.add_argument('--out',required=True)
    p.add_argument('--window',type=int,required=True);p.add_argument('--stride',type=int,default=8)
    p.add_argument('--history-frames',type=int,default=4)
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=0);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lambda-geo',type=float,default=.05);p.add_argument('--geometry-mode',choices=['full','soft'],default='full')
    p.add_argument('--warmup-epochs',type=float,default=2.)
    p.add_argument('--min-recall',type=float,default=0.)
    p.add_argument('--steps-per-epoch',type=int,help='Smoke tests only; not for formal comparison')
    a=p.parse_args()
    if min(a.window,a.stride,a.history_frames,a.epochs,a.batch_size)<=0 or a.workers<0 or a.lr<=0:
        p.error('Invalid training dimensions or learning rate')
    if a.history_frames>a.window:p.error('history-frames cannot exceed window')
    if a.lambda_geo<0 or a.warmup_epochs<0 or not 0<=a.min_recall<=1:p.error('Invalid weight/recall')
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    device=torch.device(a.device);torch.set_num_threads(2);torch.manual_seed(a.seed);random.seed(a.seed)
    out=Path(a.out)
    if (out/'last.pt').exists():raise FileExistsError('Choose a new output directory; this entry point does not resume')
    out.mkdir(parents=True,exist_ok=True)
    train=EKFPriorDataset(a.manifest,prior_cache=a.prior_cache,split='train',window=a.window,stride=a.stride,
                          history_frames=a.history_frames)
    val=EKFPriorDataset(a.manifest,prior_cache=a.prior_cache,split='val',window=a.window,stride=a.stride,
                        history_frames=a.history_frames)
    if not len(train) or not len(val):raise ValueError('Empty train or validation split')
    loader=ekf_loader(train,a.batch_size,a.workers,shuffle=True,pin_memory=device.type=='cuda',seed=a.seed)
    vloader=ekf_loader(val,a.batch_size,a.workers,pin_memory=device.type=='cuda')
    net=EKFResidualNet(history_frames=a.history_frames).to(device)
    ema=copy.deepcopy(net).eval()
    for param in ema.parameters():param.requires_grad_(False)
    optimizer=torch.optim.Adam(net.parameters(),lr=a.lr)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs)
    manifest=json.loads(Path(a.manifest).read_text());logs=[];best=math.inf
    run_start=time.perf_counter()
    initial=validate(net,vloader,device);sync(device)
    atomic_json(out/'initial_validation.json',initial)
    atomic_json(out/'run_config.json',vars(a))
    print(json.dumps({'initial_validation':initial}),flush=True)
    steps=math.ceil(len(train)/a.batch_size)
    if a.steps_per_epoch:steps=min(steps,a.steps_per_epoch)
    for epoch in range(a.epochs):
        start=time.perf_counter();net.train();total_loss=0.;n=0
        for i,batch in enumerate(loader):
            batch=tree_to(batch,device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction=net(batch['inputs'])
            sup=supervised_loss(prediction,batch['targets'])
            warm=max(1,round(a.warmup_epochs*steps))
            lam=a.lambda_geo*min(1.,(epoch*steps+i)/warm) if a.warmup_epochs else a.lambda_geo
            if lam:
                term=(geometry_term if a.geometry_mode=='full' else soft_geometry_term)(prediction,batch['inputs'],batch['targets'])
                loss=sup+lam*term[0]/term[1].clamp_min(1)
            else:loss=sup
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for target,source in zip(ema.parameters(),net.parameters()):target.lerp_(source,.01)
                for target,source in zip(ema.buffers(),net.buffers()):target.copy_(source)
            total_loss+=float(loss.detach());n+=1
            if i+1>=steps:break
        sync(device);train_seconds=time.perf_counter()-start
        scheduler.step();vstart=time.perf_counter()
        report=validate(ema,vloader,device);sync(device)
        val_seconds=time.perf_counter()-vstart
        row=dict(epoch=epoch,mean_train_loss=total_loss/max(n,1),lr=optimizer.param_groups[0]['lr'],
                 lambda_geo=lam,train_wall_seconds=train_seconds,validation_wall_seconds=val_seconds,
                 epoch_wall_seconds=time.perf_counter()-start,total_wall_seconds=time.perf_counter()-run_start,
                 train_windows=len(train),validation_windows=len(val),**report)
        logs.append(row);atomic_json(out/'training_log.json',logs)
        ckpt=dict(model_name='ekf_residual',baseline_revision=BASELINE_REVISION,window=a.window,stride=a.stride,
                  history_frames=a.history_frames,config_hash=manifest['config_hash'],epoch=epoch,
                  model=net.state_dict(),ema_model=ema.state_dict(),optimizer=optimizer.state_dict(),
                  run_config=vars(a),logs=logs,selected_weights='ema_model',objective='ekf_state_residual_supervision_geometry')
        temp=out/'last.tmp';torch.save(ckpt,temp);os.replace(temp,out/'last.pt')
        score=report['all_true_position_rmse_m']
        if score is not None and report['point_recall']>=a.min_recall and score<best:
            best=score;temp=out/'best.tmp';torch.save(ckpt,temp);os.replace(temp,out/'best_position.pt')
        print(json.dumps(row),flush=True)
    train.close();val.close()
    sync(device)
    atomic_json(out/'wall_clock.json',dict(total_wall_seconds=time.perf_counter()-run_start,
                 scope='includes initial validation, all epochs, validation and checkpoint writes; excludes prior-cache build'))


if __name__=='__main__':main()
