"""Compact causal network correcting a frozen, observable-only EKF prior.

The final layer starts at zero: initial state and class scores equal the EKF output.
No labels, target IDs, reflection path IDs, or future frames enter forward().
"""
import torch
from torch import nn
from .common import SpatialEncoder


class EKFResidualNet(nn.Module):
    def __init__(self, dim=48, history_frames=4):
        super().__init__()
        if history_frames<1:raise ValueError('history_frames must be positive')
        self.history_frames=history_frames
        self.spatial=SpatialEncoder(dim,physics=False)
        self.temporal=nn.GRU(dim,dim,batch_first=True)
        self.physical=nn.Sequential(nn.Linear(7,dim),nn.ReLU(),nn.Linear(dim,dim))
        self.point=nn.Sequential(nn.Linear(23,dim),nn.ReLU(),nn.Linear(dim,dim))
        self.fuse=nn.Sequential(nn.Linear(4*dim,dim),nn.ReLU(),nn.Linear(dim,dim),nn.ReLU())
        self.delta=nn.Linear(dim,10)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)

    def forward(self,inputs):
        prior=inputs['ekf_prior']
        rd=inputs['rd_data'][:,-self.history_frames:].float()
        rd=rd.sign()*torch.log1p(rd.abs())/5
        station_mask=inputs['bs_mask'][:,-rd.shape[1]:]
        encoded=self.spatial(rd,station_mask)
        n,t,b,d=encoded.shape
        sequence=encoded.permute(0,2,1,3).reshape(n*b,t,d)
        states,_=self.temporal(sequence)
        station=states[:,-1].reshape(n,b,d)
        valid=inputs['bs_mask'][:,-1].float()
        global_station=(station*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        phys=inputs['phys_state'][:,-1].float()/rd.new_tensor([30,550,40,3.14159265,1,1,128])
        context=self.physical(phys)
        pc=inputs['point_cloud'][:,-1].float()/rd.new_tensor([300,300,300,550,3.14159265,1.57079633,40,30,5,.1,.1,1])
        prior_point=torch.cat((pc,prior['position']/300,prior['velocity']/40,
                               prior['class_logits']/10,prior['micro_probability'][...,None]),-1)
        point=self.point(prior_point)
        p=point.shape[2]
        h=self.fuse(torch.cat((point,station[:,:,None,:].expand(-1,-1,p,-1),
                               context[:,:,None,:].expand(-1,-1,p,-1),
                               global_station[:,None,None,:].expand(-1,b,p,-1)),-1))
        delta=self.delta(h)
        return dict(class_logits=prior['class_logits']+delta[...,:4],
                    position=prior['position']+10*delta[...,4:7],
                    velocity=prior['velocity']+10*delta[...,7:10],
                    mask=prior['mask'])
