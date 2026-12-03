"""Baseline 2: RD CNN+unidirectional LSTM and aligned micro-spectrogram CNN+LSTM.
No bidirectionality, no future frames, no physical losses, no uncertainty weights.
"""
import torch
from torch import nn
from .common import SpatialEncoder,PointHeads,normalize_inputs
from micro_doppler import prepare_micro_inputs,align_history


class CNNLSTMMicroDoppler(nn.Module):
    def __init__(self,dim=64):
        super().__init__();self.spatial=SpatialEncoder(dim)
        self.temporal=nn.LSTM(dim,128,num_layers=2,batch_first=True,bidirectional=False)
        self.station_projection=nn.Linear(128,dim)
        self.micro_cnn=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,32,3,stride=2,padding=1),
            nn.ReLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(128,dim),nn.ReLU())
        self.micro_lstm=nn.LSTM(dim+1,64,num_layers=1,batch_first=True,bidirectional=False)
        self.micro_score=nn.Linear(64,1);self.heads=PointHeads(dim)
    def forward(self,inputs):
        inputs=prepare_micro_inputs(inputs);rd,point,_=normalize_inputs(inputs)
        spatial=self.spatial(rd,inputs['bs_mask']);N,T,B,D=spatial.shape;P=point.shape[-2]
        sequence,_=self.temporal(spatial.permute(0,2,1,3).reshape(N*B,T,D))
        station=self.station_projection(sequence[:,-1]).reshape(N,B,D)
        spec,mask=align_history(inputs)
        encoded=self.micro_cnn(spec.reshape(-1,1,32,8)).reshape(N,T,B,P,D)
        encoded=encoded*mask[...,None]
        data=torch.cat([encoded,mask[...,None].float()],-1).permute(0,2,3,1,4).reshape(N*B*P,T,D+1)
        temporal,_=self.micro_lstm(data);micro=temporal[:,-1].reshape(N,B,P,D)
        available=mask.any(1);micro=micro*available[...,None]
        prediction=self.heads(station,point[:,-1],inputs,extra=micro)
        evidence=self.micro_score(micro).squeeze(-1)*available
        # Joint class logits train the micro branch through the same supervised CE.
        offset=torch.stack([evidence*0,.5*evidence,-.5*evidence,evidence*0],-1)
        prediction['class_logits']=prediction['class_logits']+offset
        prediction['micro_probability']=torch.where(available,evidence.sigmoid(),.5)
        return prediction
