"""Baseline 3: proposal Sec.3.2.4 perceptual network, Ldet only.
Keep observed-state MLP; remove ALL physical losses, adaptive loss weights and sigma.
"""
import torch
from torch import nn
from .common import SpatialEncoder,PointHeads,normalize_inputs,positional_encoding


class PerceptionNetNoPhysicsLoss(nn.Module):
    def __init__(self,dim=64):
        super().__init__();self.spatial=SpatialEncoder(dim,physics=True)
        layer=nn.TransformerEncoderLayer(dim,8,dim*4,dropout=0.,batch_first=True)
        self.temporal=nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
        self.state_encoder=nn.Sequential(nn.Linear(7,dim),nn.ReLU(),nn.Linear(dim,dim))
        self.fusion=nn.Sequential(nn.Linear(3*dim,dim),nn.ReLU())
        self.heads=PointHeads(dim)
    def forward(self,inputs):
        rd,point,phys=normalize_inputs(inputs);x=self.spatial(rd,inputs['bs_mask']);N,T,B,D=x.shape
        spatial=x[:,-1];sequence=x.permute(0,2,1,3).reshape(N*B,T,D)
        sequence=sequence+positional_encoding(T,D,sequence.device,sequence.dtype)
        mask=torch.ones((T,T),device=x.device,dtype=torch.bool).triu(1)
        temporal=self.temporal(sequence,mask=mask)[:,-1].reshape(N,B,D)
        state=self.state_encoder(phys[:,-1]);station=self.fusion(torch.cat([spatial,temporal,state],-1))
        return self.heads(station,point[:,-1],inputs)

PGSTGSNet=PerceptionNetNoPhysicsLoss
