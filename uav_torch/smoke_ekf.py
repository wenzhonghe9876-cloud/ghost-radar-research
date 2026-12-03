"""Small IF forward/backward and exact zero-initialized EKF residual check."""
import argparse
import json
import torch
from config import Config
from scene_torch import Scene
from radar_torch import generate_chunk
from dataset_torch import UAVDataset,make_loader
from baselines.traditional import TraditionalBaseline
from baselines.ekf_residual import EKFResidualNet
from evaluate import supervised_loss
from tensor_utils import tree_to


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    torch.set_num_threads(2);torch.manual_seed(42)
    cfg=Config(mode='if',range_bins=64,n_chirps=32,max_paths=3)
    scene=Scene('S1',num_bs=3,num_targets=2,duration=1.,device=a.device,config=cfg)
    raw=generate_chunk(scene,0,8)
    dataset=UAVDataset(memory=[dict(episode_id=0,group_id=0,split='train',tensors=raw)],
                       radar_config=cfg.to_dict(),window=4)
    batch=next(iter(make_loader(dataset,1,workers=0)))
    batch=tree_to(batch,a.device)
    prior=TraditionalBaseline()(batch['inputs'])
    inputs=dict(batch['inputs'],ekf_prior={k:prior[k] for k in
                ('position','velocity','class_logits','mask','micro_probability')})
    net=EKFResidualNet(history_frames=4).to(a.device).eval()
    prediction=net(inputs)
    for key in ('position','velocity','class_logits'):
        torch.testing.assert_close(prediction[key],prior[key],rtol=0,atol=0)
    net.train();prediction=net(inputs);loss=supervised_loss(prediction,batch['targets'])
    loss.backward()
    assert torch.isfinite(loss) and all(x.grad is None or torch.isfinite(x.grad).all() for x in net.parameters())
    print(json.dumps({'status':'passed','zero_residual_exact':True,'loss':float(loss.detach()),
                      'position_shape':list(prediction['position'].shape)}))


if __name__=='__main__':main()
