"""One-command environment + IF + shared tensors + all three baselines + backward check."""
import argparse
import json
import time
from pathlib import Path
import torch
from check_environment import check
from config import Config
from scene_torch import Scene
from radar_torch import generate_chunk
from dataset_torch import UAVDataset,make_loader
from micro_doppler import prepare_micro_inputs
from evaluate import build_model,supervised_loss,Metrics,BASELINE_REVISION


def run(device='cpu',strict=False):
    torch.set_num_threads(2);torch.manual_seed(42)
    result=check(device,strict);cfg=Config(mode='if',range_bins=64,n_chirps=32,max_paths=3)
    scene=Scene('S1',num_bs=3,num_targets=2,duration=1.,device=device,config=cfg)
    raw=generate_chunk(scene,0,8)
    dataset=UAVDataset(memory=[dict(episode_id=0,group_id=0,split='train',tensors=raw)],radar_config=cfg.to_dict(),window=4)
    batch=next(iter(make_loader(dataset,2,workers=0)))
    inputs=prepare_micro_inputs(batch['inputs'])
    result['baseline_revision']=BASELINE_REVISION;result['micro_observations']=int(inputs['md_mask'].sum())
    result['results']={}
    for name in ('traditional','cnn','pg'):
        model=build_model(name).to(device);model.eval() if name=='traditional' else model.train()
        prediction=model(inputs)
        assert 'log_sigma' not in prediction
        assert all(torch.isfinite(x).all() for x in prediction.values())
        report=dict(output_shape=list(prediction['position'].shape))
        if name!='traditional':
            optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);optimizer.zero_grad(set_to_none=True)
            loss=supervised_loss(prediction,batch['targets']);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step();report['loss']=float(loss.detach());report['optimizer_step']='passed'
        else:report['inference']='passed'
        result['results'][name]=report
    if str(device).startswith('cuda'):torch.cuda.synchronize()
    result['status']='passed';return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--strict',action='store_true');p.add_argument('--out',default='smoke_result.json')
    args=p.parse_args();report=run(args.device,args.strict);text=json.dumps(report,indent=2)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(text);print(text)
