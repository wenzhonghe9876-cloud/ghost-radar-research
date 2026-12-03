"""Shared tensor metrics and evaluation CLI; no hidden training/test labels in inputs."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from dataset_torch import UAVDataset,make_loader
from tensor_utils import tree_to
from micro_doppler import prepare_micro_inputs


MODEL_ALIASES={'traditional_md':'traditional','cnn_lstm_md':'cnn','perception_nophysics':'pg'}
BASELINE_REVISION='torch27-md-v1'


def resolve_model_name(name):return MODEL_ALIASES.get(name,name)


def require_micro_dataset(dataset,allow_no_micro=False):
    cfg=dataset.radar_config
    valid=cfg.get('mode')=='if' and cfg.get('micro_doppler',False) and cfg.get('n_chirps',0)>=16
    if not valid and not allow_no_micro:
        raise ValueError('This dataset has no usable synthesized micro-Doppler (need mode=if, micro_doppler=True, chirps>=16). '
                         'Existing fast RD may only run as an explicit --allow-no-micro ablation; no data are overwritten.')


def build_model(name):
    name=resolve_model_name(name)
    if name=='cnn':
        from baselines.cnn_lstm import CNNLSTMMicroDoppler
        return CNNLSTMMicroDoppler()
    if name=='pg':
        from baselines.pg_stgsnet import PerceptionNetNoPhysicsLoss
        return PerceptionNetNoPhysicsLoss()
    if name=='traditional':
        from baselines.traditional import TraditionalBaseline
        return TraditionalBaseline()
    raise ValueError(name)


def supervised_loss(pred,targets):
    labels=targets['labels']; mask=pred['mask']&targets['label_mask']
    ce=F.cross_entropy(pred['class_logits'].reshape(-1,4),labels[...,0].long().reshape(-1),reduction='none').reshape(mask.shape)
    classification=(ce*mask).sum()/mask.sum().clamp_min(1)
    true=mask&(labels[...,0]==1)
    error=pred['position']-labels[...,7:10];verror=pred['velocity']-labels[...,10:13]
    position=(F.smooth_l1_loss(error/10,torch.zeros_like(error),reduction='none').sum(-1)*true).sum()/true.sum().clamp_min(1)
    velocity=(F.smooth_l1_loss(verror/10,torch.zeros_like(verror),reduction='none').sum(-1)*true).sum()/true.sum().clamp_min(1)
    return classification+position+.25*velocity



class Metrics:
    def __init__(self,device):
        # 16 confusion, squared position/velocity error, count, grid TP/FP/FN, total cells/correct.
        self.values=torch.zeros(24,device=device,dtype=torch.float64)
    @torch.no_grad()
    def update(self,pred,targets,inputs):
        valid=pred['mask']&targets['label_mask'];actual=targets['labels'][...,0].long();guess=pred['class_logits'].argmax(-1)
        pair=actual[valid]*4+guess[valid];self.values[:16]+=torch.bincount(pair,minlength=16).to(torch.float64)
        good=valid&(actual==1)&(guess==1)
        self.values[16]+=((pred['position']-targets['labels'][...,7:10]).square().sum(-1)*good).sum()
        self.values[17]+=((pred['velocity']-targets['labels'][...,10:13]).square().sum(-1)*good).sum();self.values[18]+=good.sum()
        N,B,P=valid.shape;G=targets['grid_labels'].shape[-1]
        xy=(pred['position'][...,:2]/2).floor().long();inside=(xy>=0).all(-1)&(xy<G).all(-1)
        select=valid&(guess==1)&inside
        occupancy=torch.zeros((N,B,G*G),device=valid.device,dtype=torch.long)
        index=(xy[...,1].clamp(0,G-1)*G+xy[...,0].clamp(0,G-1))
        occupancy.scatter_reduce_(2,index,select.long(),reduce='amax',include_self=True)
        predicted=occupancy.reshape(N,B,G,G).bool();truth=targets['grid_labels']==1
        bs=inputs['bs_mask'][:,-1,:,None,None]
        self.values[19]+=((predicted&truth)&bs).sum();self.values[20]+=((predicted&~truth)&bs).sum();self.values[21]+=((~predicted&truth)&bs).sum()
        self.values[22]+=bs.sum()*G*G;self.values[23]+=((predicted==truth)&bs).sum()
    def compute(self):
        x=self.values; cm=x[:16].reshape(4,4);tp=cm[1,1];fp=cm[:,1].sum()-tp;fn=cm[1,:].sum()-tp
        def scalar(v):return float(v.detach().cpu())
        return dict(point_confusion=cm.long().cpu().tolist(),point_precision=scalar(tp/(tp+fp).clamp_min(1)),
                    point_recall=scalar(tp/(tp+fn).clamp_min(1)),point_f1=scalar(2*tp/(2*tp+fp+fn).clamp_min(1)),
                    matched_true_point_count=int(x[18]),
                    matched_true_point_position_rmse_m=scalar((x[16]/x[18]).sqrt()) if x[18]>0 else None,
                    matched_true_point_velocity_rmse_mps=scalar((x[17]/x[18]).sqrt()) if x[18]>0 else None,
                    true_grid_f1=scalar(2*x[19]/(2*x[19]+x[20]+x[21]).clamp_min(1)),
                    true_grid_iou=scalar(x[19]/(x[19]+x[20]+x[21]).clamp_min(1)),
                    binary_grid_accuracy=scalar(x[23]/x[22].clamp_min(1)))


@torch.no_grad()
def evaluate_loader(model,loader,device,max_batches=None):
    model.eval();metrics=Metrics(device)
    for i,batch in enumerate(loader):
        batch=tree_to(batch,device,non_blocking=True);batch['inputs']=prepare_micro_inputs(batch['inputs']);prediction=model(batch['inputs']);metrics.update(prediction,batch['targets'],batch['inputs'])
        if max_batches is not None and i+1>=max_batches:break
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--model',choices=['cnn','pg','traditional','traditional_md','cnn_lstm_md','perception_nophysics'],default='traditional')
    p.add_argument('--checkpoint');p.add_argument('--split',choices=['train','val','test','calibration'],default='test');p.add_argument('--window',type=int,default=8)
    p.add_argument('--stride',type=int,default=8);p.add_argument('--batch-size',type=int,default=2);p.add_argument('--workers',type=int,default=0)
    p.add_argument('--device',default='cpu');p.add_argument('--out',default='evaluation.json');p.add_argument('--max-batches',type=int)
    p.add_argument('--allow-no-micro',action='store_true',help='Explicit old fast-RD / missing-MD ablation only')
    args=p.parse_args();args.model=resolve_model_name(args.model);torch.set_num_threads(4);device=torch.device(args.device)
    if args.model!='traditional' and not args.checkpoint:p.error('Learned models require --checkpoint')
    if args.checkpoint:
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        if checkpoint.get('baseline_revision')!=BASELINE_REVISION:raise ValueError('Old architecture checkpoint is incompatible; retrain the adapted baseline')
        if checkpoint['model_name']!=args.model:raise ValueError('Checkpoint model mismatch')
        manifest=json.loads(Path(args.manifest).read_text())
        if manifest['config_hash']!=checkpoint['config_hash']:raise ValueError('Checkpoint and data configuration differ')
        if args.window!=checkpoint['window']:raise ValueError('Use the training window length')
    dataset=UAVDataset(args.manifest,split=args.split,window=args.window,stride=args.stride)
    require_micro_dataset(dataset,args.allow_no_micro)
    if len(dataset)==0:raise ValueError('No evaluation windows')
    loader=make_loader(dataset,args.batch_size,args.workers,pin_memory=device.type=='cuda');model=build_model(args.model).to(device)
    if args.checkpoint:model.load_state_dict(checkpoint['ema_model'])
    result=evaluate_loader(model,loader,device,args.max_batches).compute()
    result.update(model=args.model,baseline_revision=BASELINE_REVISION,allow_no_micro=args.allow_no_micro,split=args.split,window=args.window,limited_batches=args.max_batches,
                  warning='Point and per-station binary true-grid metrics, not object AP/MOTA or complete benchmark.')
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
