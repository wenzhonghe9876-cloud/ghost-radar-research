"""Read-only, streaming comparison of three baselines on exactly the same windows.
No change to data generation, split, model, loss, or checkpoint format.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import torch
from dataset_torch import UAVDataset,make_loader,atomic_json
from evaluate import Metrics,build_model,require_micro_dataset,BASELINE_REVISION
from micro_doppler import prepare_micro_inputs
from tensor_utils import tree_to

MODELS=('traditional','cnn','pg')


def sha256(path):
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def metric_summary(values):
    metrics=Metrics('cpu');metrics.values=values.double().cpu();result=metrics.compute()
    cm=metrics.values[:16].reshape(4,4)
    result['ghost_false_accept_rate']=float(cm[2,1]/cm[2].sum()) if cm[2].sum()>0 else None
    result['observed_candidates']=int(cm.sum())
    return result


class CurveAccumulator:
    """Bounded-memory histograms over ALL evaluated windows, independent of figure export cap."""
    def __init__(self,device):
        self.positive=torch.zeros(101,device=device,dtype=torch.long)
        self.negative=torch.zeros_like(self.positive)
        self.errors=torch.zeros(1001,device=device,dtype=torch.long)
    def update(self,pred,targets):
        valid=pred['mask']&targets['label_mask'];truth=targets['labels'][...,0].long()
        score=pred['class_logits'].softmax(-1)[...,1];bins=(score*100).long().clamp(0,100)
        self.positive+=torch.bincount(bins[valid&(truth==1)],minlength=101)
        self.negative+=torch.bincount(bins[valid&(truth!=1)],minlength=101)
        good=valid&(truth==1)&(pred['class_logits'].argmax(-1)==1)
        error=(pred['position']-targets['labels'][...,7:10]).norm(dim=-1)
        self.errors+=torch.bincount((error[good]*10).long().clamp(0,1000),minlength=1001)
    def compute(self):
        return dict(positive_score_hist=self.positive.cpu().tolist(),negative_score_hist=self.negative.cpu().tolist(),
                    position_error_hist=self.errors.cpu().tolist(),error_bin_m=.1,error_overflow_m=100.,
                    note='PR uses score bins 0.01; conditional error CDF uses 0.1 m bins, last bin >=100 m.')


def subset(data,index):return {k:v[index:index+1] for k,v in data.items() if torch.is_tensor(v)}


def load_models(args,manifest):
    result={};provenance={};warnings=[]
    for name,path in [('traditional',None),('cnn',args.cnn_checkpoint),('pg',args.pg_checkpoint)]:
        model=build_model(name)
        if path:
            c=torch.load(path,map_location='cpu',weights_only=True)
            if c.get('baseline_revision')!=BASELINE_REVISION or c['model_name']!=name:raise ValueError(f'{name}: incompatible checkpoint')
            if c['config_hash']!=manifest['config_hash'] or c['window']!=args.window:raise ValueError(f'{name}: config/window mismatch')
            model.load_state_dict(c['ema_model'])
            provenance[name]=dict(checkpoint=Path(path).name,sha256=sha256(path),epoch=c['epoch'],training_snapshot=c['snapshot_sha256'])
        result[name]=model.to(args.device).eval()
    if provenance['cnn']['training_snapshot']!=provenance['pg']['training_snapshot']:
        warnings.append('Training snapshots differ; this is not a controlled training-data comparison.')
    if provenance['cnn']['epoch']!=provenance['pg']['epoch']:warnings.append('Checkpoint epochs differ; verify training budget before comparison.')
    return result,provenance,warnings


@torch.no_grad()
def collect(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'comparison.json').exists() or (out/'frames').exists():
        raise FileExistsError('Use a new output directory; existing results are never silently mixed/overwritten')
    manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    dataset=UAVDataset(args.manifest,split=args.split,window=args.window,stride=args.stride)
    require_micro_dataset(dataset,args.allow_no_micro)
    if not len(dataset):raise ValueError('No evaluation windows')
    usable=[e for e,n in zip(dataset.episodes,dataset.counts) if n]
    selected=args.episode if args.episode is not None else usable[0]['episode_id']
    if selected not in [e['episode_id'] for e in usable]:raise ValueError('Selected episode is absent or too short')
    models,provenance,warnings=load_models(args,manifest)
    loader=make_loader(dataset,args.batch_size,args.workers,pin_memory=str(args.device).startswith('cuda'))
    lookup={e['episode_id']:e for e in dataset.episodes}
    totals={m:Metrics(args.device) for m in MODELS};curves={m:CurveAccumulator(args.device) for m in MODELS}
    grouped={m:defaultdict(lambda:torch.zeros(24,dtype=torch.float64)) for m in MODELS}
    group_windows=defaultdict(int);group_layouts=defaultdict(set)
    digest=hashlib.sha256();frames=[];seen=0;exported=0
    for batch_index,batch in enumerate(loader):
        batch=tree_to(batch,args.device,non_blocking=True);inp=prepare_micro_inputs(batch['inputs']);targets=batch['targets']
        predictions={m:model(inp) for m,model in models.items()}
        for m,pred in predictions.items():totals[m].update(pred,targets,inp);curves[m].update(pred,targets)
        for i in range(len(batch['episode_id'])):
            eid=int(batch['episode_id'][i]);fid=int(inp['frame_id'][i,-1]);entry=lookup[eid]
            digest.update(f'{eid}:{fid}\n'.encode());seen+=1
            keys=[('level',entry['level']),('num_bs',str(len(entry['scene']['bs']))),('num_targets',str(len(entry['scene']['targets']['kind'])))]
            for key in keys:group_windows[key]+=1;group_layouts[key].add(entry['group_id'])
            for m,pred in predictions.items():
                metrics=Metrics(args.device);metrics.update(subset(pred,i),subset(targets,i),subset(inp,i))
                values=metrics.values.cpu()
                for key in keys:grouped[m][key]+=values
            if eid==selected and exported<args.export_frames:
                record=dict(episode_id=eid,frame_id=fid,time=float(inp['time'][i,-1]),
                    inputs={k:inp[k][i,-1].detach().cpu() for k in ('rd_data','point_cloud','point_mask','bs_positions','bs_mask','radar_meta','md_spectrum','md_mask')},
                    targets={k:v[i].detach().cpu() for k,v in targets.items()},
                    predictions={m:{k:v[i].detach().cpu() for k,v in pred.items()} for m,pred in predictions.items()})
                relative=f'frames/episode_{eid:06d}_frame_{fid:08d}.pt';path=out/relative;path.parent.mkdir(exist_ok=True)
                torch.save(record,path);frames.append(relative);exported+=1
        if (batch_index+1)%20==0:print(f'evaluated {seen}/{len(dataset)} windows; exported {exported}',flush=True)
        if args.max_batches is not None and batch_index+1>=args.max_batches:break
    report=dict(version='uav-viz-1',baseline_revision=BASELINE_REVISION,config=manifest['config'],config_hash=manifest['config_hash'],
        evaluation=dict(split=args.split,window=args.window,stride=args.stride,windows=seen,available_windows=len(dataset),
                        complete=seen==len(dataset),sample_sha256=digest.hexdigest(),manifest_sha256=sha256(args.manifest)),
        provenance=provenance,warnings=warnings,export=dict(episode=selected,frames=frames,limit=args.export_frames,
            note='Visual exports are a bounded subset; aggregate metrics use all evaluated windows.'),
        scene=lookup[selected]['scene'],models={})
    for m in MODELS:
        groups={}
        for (axis,value),counts in grouped[m].items():
            groups.setdefault(axis,{})[value]=dict(metrics=metric_summary(counts),windows=group_windows[(axis,value)],
                                                   layouts=len(group_layouts[(axis,value)]))
        report['models'][m]=dict(overall=metric_summary(totals[m].values),groups=groups,curves=curves[m].compute())
    if seen<len(dataset):report['warnings'].append('Partial evaluation: --max-batches limited the evaluated sample.')
    if not frames:raise ValueError('No exported frames; selected episode may be beyond --max-batches')
    atomic_json(out/'comparison.json',report);dataset.close()
    return out/'comparison.json'
