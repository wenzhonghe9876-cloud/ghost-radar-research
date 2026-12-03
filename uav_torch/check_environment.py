"""Check the screenshot environment using REAL small CUDA kernels, not availability alone."""
import argparse
import json
import platform
from pathlib import Path
import torch


def check(device='cuda',strict=False):
    info=dict(python=platform.python_version(),platform=platform.platform(),torch=torch.__version__,
              torch_cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),requested_device=device)
    if strict:
        if torch.__version__.split('+')[0]!='2.7.0':raise RuntimeError('Target version is PyTorch 2.7.0; current='+torch.__version__)
        if device.startswith('cuda') and torch.version.cuda!='12.8':raise RuntimeError('Target CUDA wheel is cu128, not '+str(torch.version.cuda))
    dev=torch.device(device)
    if dev.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
        torch.cuda.set_device(dev)
        info.update(gpu=torch.cuda.get_device_name(dev),capability=torch.cuda.get_device_capability(dev),compiled_arches=torch.cuda.get_arch_list())
    x=torch.randn(2,64,128,device=dev);z=torch.complex(x,torch.randn_like(x))
    spectrum=torch.fft.fft2(z);restored=torch.fft.ifft2(spectrum)
    torch.testing.assert_close(z,restored,rtol=1e-4,atol=1e-4)
    stft=torch.stft(z[0],n_fft=32,hop_length=8,window=torch.hann_window(32,device=dev),center=False,onesided=False,return_complex=True)
    layer=torch.nn.TransformerEncoderLayer(64,8,batch_first=True,dropout=0.).to(dev)
    inp=torch.randn(2,8,64,device=dev,requires_grad=True)
    layer(inp,src_mask=torch.ones(8,8,device=dev,dtype=torch.bool).triu(1)).square().mean().backward()
    index=torch.tensor([[1,1,2]],device=dev);out=torch.zeros(1,4,device=dev)
    out.scatter_reduce_(1,index,torch.tensor([[1.,2.,3.]],device=dev),reduce='amax',include_self=True)
    assert bool(torch.isfinite(stft).all()) and bool(torch.isfinite(inp.grad).all())
    if dev.type=='cuda':torch.cuda.synchronize(dev)
    info['fft_stft_transformer_backward_scatter']='passed'
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--strict',action='store_true');p.add_argument('--out')
    args=p.parse_args();result=check(args.device,args.strict);text=json.dumps(result,indent=2)
    print(text)
    if args.out:Path(args.out).write_text(text,encoding='utf-8')
