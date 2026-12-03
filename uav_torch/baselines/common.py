import math
import torch
from torch import nn


def normalize_inputs(inputs):
    rd=inputs['rd_data'].float();rd=rd.sign()*torch.log1p(rd.abs())/5
    scales=rd.new_tensor([300,300,300,550,math.pi,math.pi/2,40,30,5,.1,.1,1])
    point=inputs['point_cloud']/scales
    phys=inputs['phys_state']/rd.new_tensor([30,550,40,math.pi,1,1,128])
    return rd,point,phys


class DepthwiseResidual(nn.Module):
    def __init__(self,dim):
        super().__init__();self.block=nn.Sequential(nn.Conv2d(dim,dim,3,padding=1,groups=dim,bias=False),
            nn.BatchNorm2d(dim),nn.ReLU(),nn.Conv2d(dim,dim,1,bias=False),nn.BatchNorm2d(dim))
    def forward(self,x):return torch.relu(x+self.block(x))


class SpatialEncoder(nn.Module):
    def __init__(self,dim=64,physics=False):
        super().__init__();self.physics=physics
        if physics:
            self.cnn=nn.Sequential(nn.Conv2d(2,32,3,2,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),
                nn.Conv2d(32,32,3,2,1,groups=32,bias=False),nn.BatchNorm2d(32),nn.ReLU(),
                nn.Conv2d(32,dim,1,bias=False),nn.BatchNorm2d(dim),nn.ReLU(),DepthwiseResidual(dim),nn.AdaptiveAvgPool2d((4,4)))
            layer=nn.TransformerEncoderLayer(dim,4,dim*2,dropout=0.,batch_first=True)
            self.spatial=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
            self.position=nn.Parameter(torch.randn(1,16,dim)*.01)
        else:
            self.cnn=nn.Sequential(nn.Conv2d(2,32,3,2,1),nn.ReLU(),nn.Conv2d(32,dim,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        self.dim=dim
    def forward(self,rd,station_mask):
        N,T,B,C,H,W=rd.shape;mask=station_mask.reshape(-1)
        # Exclude padded stations from BN statistics.
        x=self.cnn(rd.reshape(N*T*B,C,H,W)[mask])
        if self.physics:x=self.spatial(x.flatten(2).transpose(1,2)+self.position).mean(1)
        else:x=x.flatten(1)
        output=x.new_zeros((N*T*B,self.dim));output[mask]=x
        return output.reshape(N,T,B,self.dim)


class PointHeads(nn.Module):
    """Only class/position/velocity; no sigma branch or uncertainty parameters."""
    def __init__(self,dim=64):
        super().__init__();self.point=nn.Sequential(nn.Linear(12,dim),nn.ReLU(),nn.Linear(dim,dim))
        self.decoder=nn.Sequential(nn.Linear(dim*3,128),nn.ReLU(),nn.Linear(128,10))
    def forward(self,station,point,inputs,extra=None):
        valid=inputs['bs_mask'][:,-1].float()
        global_feature=(station*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        N,B,P,_=point.shape;feature=self.point(point)
        if extra is not None:feature=feature+extra
        x=torch.cat([feature,station[:,:,None,:].expand(-1,-1,P,-1),global_feature[:,None,None,:].expand(-1,B,P,-1)],-1)
        out=self.decoder(x)
        return dict(class_logits=out[...,:4],position=inputs['point_cloud'][:,-1,...,:3]+30*out[...,4:7].tanh(),
                    velocity=40*out[...,7:10].tanh(),mask=inputs['point_mask'][:,-1]&inputs['bs_mask'][:,-1,:,None])


def positional_encoding(length,dim,device,dtype):
    pos=torch.arange(length,device=device,dtype=dtype)[:,None]
    freq=torch.exp(torch.arange(0,dim,2,device=device,dtype=dtype)*(-math.log(10000)/dim))
    pe=torch.zeros((length,dim),device=device,dtype=dtype);pe[:,0::2]=(pos*freq).sin();pe[:,1::2]=(pos*freq).cos()
    return pe
