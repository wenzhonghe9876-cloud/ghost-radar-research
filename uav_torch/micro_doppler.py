"""Shared observable-only micro-Doppler preprocessing for PyTorch 2.7.
Uses measured range/velocity and complex RD; NEVER labels, rotor RPM or path IDs.
A reflected UAV can retain rotor micro-Doppler: the score is evidence, not truth.
"""
import math
import torch

FEATURE_NAMES=('sideband_ratio','normalized_width','spectral_entropy','flatness','time_variation','quality')


def _resample_spec(spec,freq_bins=32,time_bins=8):
    # Bilinear interpolation is deterministic on CPU. CUDA may differ at roundoff.
    return torch.nn.functional.interpolate(spec[:,None],size=(freq_bins,time_bins),mode='bilinear',align_corners=False)[:,0]


@torch.no_grad()
def prepare_micro_inputs(inputs,tile=1024):
    """Return inputs plus md_spectrum [N,T,B,P,32,8], md_features [...,6], md_mask.

    Kept outside Dataset workers so FFT stays on the main process's selected device.
    All three methods call this exact transform (cached within a prepared batch).
    """
    if 'md_spectrum' in inputs:return inputs
    rd=inputs['rd_data'].float();points=inputs['point_cloud'];N,T,B,_,H,W=rd.shape;P=points.shape[-2]
    if 'radar_meta' not in inputs:raise KeyError('Use adapted UAVDataset: radar_meta is required')
    meta=inputs['radar_meta'];valid=inputs['point_mask']&inputs['bs_mask'][...,None]
    # Old fast-RD data has no synthesized rotor modulation. Never label it real MD.
    valid=valid&(meta[...,4]>0.5)[...,None,None]
    valid=valid&(W>=16)
    magnitude=torch.zeros((N,T,B,P,32,8),device=rd.device,dtype=torch.float32)
    features=torch.zeros((N,T,B,P,6),device=rd.device,dtype=torch.float32)
    # No labels or metadata from targets are used for selecting the range gate.
    r=points[...,3];max_range=meta[...,0,None,None]
    index=(r/max_range*H).round().long().clamp(0,H-1)
    complex_rd=torch.complex(rd[:,:,:,0],rd[:,:,:,1])
    rows=complex_rd.gather(-2,index[...,None].expand(N,T,B,P,W))
    rows=rows.reshape(-1,W)
    velocity=points[...,6].reshape(-1)
    wavelength=meta[...,3,None,None].expand(N,T,B,P).reshape(-1)
    chirp=meta[...,2,None,None].expand(N,T,B,P).reshape(-1)
    flat_valid=valid.reshape(-1);nfft=min(32,W);hop=max(1,nfft//4)
    window=torch.hann_window(nfft,device=rd.device,dtype=torch.float32)
    flat_spec=magnitude.reshape(-1,32,8);flat_features=features.reshape(-1,6)
    # This branch is one device synchronization per batch, not per path.
    if not bool(flat_valid.any()):return dict(inputs,md_spectrum=magnitude,md_features=features,md_mask=valid)
    for begin in range(0,len(rows),tile):
        end=min(len(rows),begin+tile);block=rows[begin:end]
        slow=torch.fft.ifft(torch.fft.ifftshift(block,dim=-1),dim=-1)
        time=torch.arange(W,device=rd.device)[None,:]*chirp[begin:end,None]
        carrier=2*velocity[begin:end,None]/wavelength[begin:end,None]
        # De-rotate measured body Doppler before measuring rotor sidebands.
        slow=slow*torch.polar(torch.ones_like(time),-2*math.pi*carrier*time)
        transform=torch.stft(slow,n_fft=nfft,hop_length=hop,win_length=nfft,window=window,
                             center=False,onesided=False,return_complex=True)
        power=torch.fft.fftshift(transform,dim=-2).abs().square()
        noise=power.median(dim=-2,keepdim=True).values
        clean=(power-noise).clamp_min(0)
        spectrum=clean.mean(-1);total=spectrum.sum(-1).clamp_min(1e-12)
        prob=spectrum/total[:,None]
        axis=torch.linspace(-1,1,nfft,device=rd.device)
        # Guard body main-lobe leakage. Resolution does not establish rotor RPM.
        center=torch.arange(nfft,device=rd.device)-nfft//2
        side=(prob*(center.abs()>2)[None,:]).sum(-1)
        width=(prob*axis.square()).sum(-1).clamp_min(0).sqrt()
        entropy=-(prob*prob.clamp_min(1e-12).log()).sum(-1)/math.log(nfft)
        flatness=spectrum.clamp_min(1e-12).log().mean(-1).exp()/spectrum.mean(-1).clamp_min(1e-12)
        envelope=clean.sum(-2);variation=envelope.std(-1,unbiased=False)/envelope.mean(-1).clamp_min(1e-12)
        quality=(1-noise.sum(dim=(-2,-1))*nfft/power.sum(dim=(-2,-1)).clamp_min(1e-12)).clamp(0,1)
        f=torch.stack([side,width,entropy,flatness.clamp(0,1),variation.clamp(0,3)/3,quality],-1)
        norm=clean/clean.amax(dim=(-2,-1),keepdim=True).clamp_min(1e-12)
        spec=_resample_spec(torch.log1p(20*norm)/math.log(21))
        mask=flat_valid[begin:end];flat_spec[begin:end]=spec*mask[:,None,None];flat_features[begin:end]=f*mask[:,None]
    return dict(inputs,md_spectrum=magnitude,md_features=features,md_mask=valid)


def micro_probability(features,mask):
    """Uncalibrated rotor-evidence score; neutral 0.5 if unavailable.
    Class priors/thresholds must be validated on train/val, never test labels.
    """
    side,width,entropy,flatness,variation,quality=features.unbind(-1)
    logit=5*(side-.12)+2*(width-.12)+1.5*variation-2*flatness
    probability=.5+quality*(torch.sigmoid(logit)-.5)
    return torch.where(mask,probability.clamp(.1,.95),.5)


def align_history(inputs,gate=10.):
    """Associate observed candidates backward inside the PAST window, one-to-one mutual NN.
    Slot positions are shuffled in the simulator, so slot p is never a track ID.
    Returns a history anchored to current candidates and an observation validity mask.
    """
    spec=inputs['md_spectrum'];N,T,B,P,F,S=spec.shape
    valid=inputs['point_mask']&inputs['bs_mask'][...,None];xyz=inputs['point_cloud'][...,:3]
    aligned=torch.zeros_like(spec);availability=torch.zeros_like(valid)
    aligned[:,-1]=spec[:,-1];availability[:,-1]=inputs['md_mask'][:,-1]
    anchor=xyz[:,-1].clone();active=valid[:,-1]
    for t in range(T-2,-1,-1):
        distance=torch.cdist(anchor.reshape(N*B,P,3),xyz[:,t].reshape(N*B,P,3)).reshape(N,B,P,P)
        distance=distance.masked_fill(~valid[:,t,:,None,:],float('inf')).masked_fill(~active[...,None],float('inf'))
        cost,index=distance.min(-1);reverse=distance.argmin(-2)
        query=torch.arange(P,device=spec.device)[None,None,:]
        matched=(cost<gate)&active&(reverse.gather(-1,index)==query)
        gathered=spec[:,t].gather(2,index[...,None,None].expand(N,B,P,F,S))
        available=inputs['md_mask'][:,t].gather(2,index)&matched
        aligned[:,t]=gathered*available[...,None,None];availability[:,t]=available
        prior=xyz[:,t].gather(2,index[...,None].expand(N,B,P,3))
        # Keep last anchor across a missing frame; no truth-based interpolation.
        anchor=torch.where(matched[...,None],prior,anchor)
    return aligned,availability
