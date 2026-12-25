"""V11.3.1 reconstructed offline training dataset. Run from repository root. See FULL113.md."""
import argparse, fcntl, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import h5py
import torch
BASE=Path(__file__).resolve().parents[1]/'uav_torch'
sys.path.insert(0,str(BASE))
from config import Config,SCHEMA_VERSION
from scene_torch import Scene
from radar_torch import generate_chunk
from tensor_utils import cat_chunks
from dataset_torch import atomic_json,save_shard,make_manifest,UAVDataset,collate_uav
from evaluate import supervised_loss
from thesis114 import Traditional, CNNLSTM

NAMES=['rectangle','circle','figure8','spiral','combined']
ENV=['direct','ground','wall','building','mixed']
GIB=1024**3

def require(cond,msg):
    if not cond: raise RuntimeError(msg)

def plan(seed,small=False):
    jobs=[]
    for part,size in zip(['train','val','test','ood'],[6,2,2,2] if small else [21000,4500,4500,3000]):
        rng=random.Random(seed+len(jobs))
        def balanced(values):
            v=(list(values)*math.ceil(size/len(values)))[:size]
            rng.shuffle(v)
            return v
        targets=balanced([1]*6+[2]*5+[3]*4+[5]*3+[8]*2) if not small else [1,2,3,5,8,1][:size]
        for b,k,m,e in zip(balanced([3,5,8]),targets,balanced(range(5)),balanced(range(5))):
            i=len(jobs)
            jobs.append(dict(episode_id=i,group_id=i,split=part,frames=20 if small else 200,
                             bs=b,targets=k,kind=m,environment=ENV[e],
                             layout_seed=2*i+seed,episode_seed=2*i+1+seed))
    if not small:
        groups=[[j for j in jobs if j["split"]==s] for s in ("train","val","test","ood")]
        jobs=[j for block in range(1500) for g,k in zip(groups,(14,3,3,2)) for j in g[block*k:(block+1)*k]]
    return jobs

class Flight(Scene):
    def __init__(self,j,cfg,device):
        self._kind=j['kind']
        self.env=j['environment']
        self.ood=j['split']=='ood'
        level={'direct':'S0','ground':'S0','wall':'S1','building':'S2','mixed':'S3'}[self.env]
        super().__init__(level,j['layout_seed'],j['episode_seed'],j['kind']%4,
                         j['frames']*cfg.dt,device,j['bs'],j['targets'],cfg)
        self.kind.fill_(j['kind'])
        self.center[:,2]=10+(self.center[:,2]-60)*65/230
        self.a=25+self.a.remainder(42)
        self.b=20+self.b.remainder(35)
        self.speed=3+(self.speed-2)*.82
        self.r0=self.r0.clamp(18,45)
        self.growth=self.growth.clamp(max=1.)
        self.max_order=1 if self.env!='mixed' else 2
        self._sequences()
        self.clutter_count=4 if self.env=='mixed' else 0
        self.snr_ref=10+(j['episode_seed']%17)*.5
        g=torch.Generator().manual_seed(j['layout_seed'])
        self.bs[:,2]=1.5+torch.rand(self.B,generator=g).to(device)*5
        if self.ood:
            self.bs[:,:2]=150+(self.bs[:,:2]-150)*.78
        if self.M>1:
            self.plane_extent[1:,0]*=.55 if self.ood else .8
            self.plane_extent[1:,1]=40.
            self.plane_p[1:,2]=40.

        # Reparameterize the planar curves by arclength once per episode.
        ticks=torch.arange(-2,j['frames']+3,device=self.device)*cfg.dt
        u=torch.linspace(-3.,self.duration*12+4,8192,device=self.device)
        curve=self.raw_curve(u)
        ds=(curve[1:]-curve[:-1]).norm(dim=-1).cumsum(0)
        arc=torch.cat([torch.zeros_like(ds[:1]),ds])
        base=torch.maximum(arc[torch.searchsorted(u,0.)],self.speed*.11)
        goal=base+ticks[:,None]*self.speed
        require(goal.min()>=0 and (goal[-1]<arc[-1]).all(),'curve too short')
        pos=torch.searchsorted(arc.T.contiguous(),goal.T.contiguous()).T.clamp(1,len(u)-1)
        def pick(x,i):
            return x.gather(0,i)
        frac=(goal-pick(arc,pos-1))/(pick(arc,pos)-pick(arc,pos-1)).clamp_min(1e-8)
        xy=torch.stack([pick(v,pos-1)*(1-frac)+pick(v,pos)*frac for v in curve.unbind(-1)],-1)
        self.samples=self.center[None]+torch.cat([xy,3*(.4*ticks[:,None]+self.phase).sin().unsqueeze(-1)],-1)

    def positions(self,t):
        f=t/self.config.dt+2
        i=f.floor().long().clamp(0,len(self.samples)-2)
        return torch.lerp(self.samples[i],self.samples[i+1],(f-i)[:,None,None])

    def raw_curve(self,t):
        t=t[:,None]
        speed=self.speed[None,:]
        a,b=self.a,self.b
        u=self.phase+speed*t/a
        # Smooth rectangular loop, circle, figure eight, expanding spiral, woven arc.
        q=self.phase+speed*t/(1.7*torch.maximum(a,b))
        w=self.phase+speed*t/(a*a+4*b*b).sqrt()
        r=self.r0+self.growth*t.clamp(max=self.duration)
        theta=self.phase+speed*t/(self.r0+self.duration*self.growth)
        h=self.phase+speed*t/(a*1.35)
        xy=[(a*torch.tanh(1.65*q.cos()),b*torch.tanh(1.65*q.sin())),
            (a*u.cos(),a*u.sin()),(a*w.sin(),b*(2*w).sin()),
            (r*theta.cos(),r*theta.sin()),
            (a*(h.cos()+.1*(3*h).cos()),a*(h.sin()+.1*(2*h).sin()))]
        x,y=xy[self.trajectory_kind]
        return torch.stack([x,y],-1)

    @property
    def trajectory_kind(self):
        return self._kind

    def geometry(self,t):
        d=super().geometry(t)
        seq=self.sequence
        if self.env=='direct':
            d['valid'][...,1:]=False
        if self.env in ('wall','building'):
            d['valid'] &= ~(seq==0).any(-1)
        # Direct line segment intersects a finite vertical panel.
        p=self.positions(t)[:,None,:,:]
        origin=self.bs[None,:,None,:]
        ray=p-origin
        for k in range(1,self.M):
            n=self.plane_n[k]
            den=(ray*n).sum(-1)
            u=((self.plane_p[k]-origin)*n).sum(-1)/torch.where(den.abs()>1e-6,den,1.)
            delta=origin+u[...,None]*ray-self.plane_p[k]
            hit=(den.abs()>1e-6)&(u>0)&(u<1)
            hit &= (delta*self.plane_u[k]).sum(-1).abs()<=self.plane_extent[k,0]
            hit &= (delta*self.plane_v[k]).sum(-1).abs()<=self.plane_extent[k,1]
            d['valid'][...,0] &= ~hit
        return d

def make_episode(root,job,cfg,device,chunk,tag):
    scene=Flight(job,cfg,device)
    pieces=[]
    for i in range(0,job['frames'],chunk):
        data=generate_chunk(scene,i,min(chunk,job['frames']-i))
        data['rd_data']=data['rd_data'].float()
        pieces.append({k:v.cpu() for k,v in data.items()})
    x=cat_chunks(pieces)
    require(all(torch.isfinite(v).all() for v in x.values() if v.is_floating_point()),'NaN/Inf')
    peak=float(x['rd_data'].abs().max())
    if peak<=torch.finfo(torch.float16).max:
        x['rd_data']=x['rd_data'].half()
    else:
        print(f"[FP32 FALLBACK] episode={job['episode_id']} peak={peak}",flush=True)
    precision=str(x['rd_data'].dtype).split('.')[-1]
    pos=x['truth_state'][...,:3]
    require(((pos[...,:2]>=0)&(pos[...,:2]<=300)).all() and ((pos[...,2]>=5)&(pos[...,2]<=80)).all(),'bounds')
    mask=x['point_mask']
    require(not (mask & ~x['label_mask']).any(),'orphan point')
    lab=x['labels']
    # Unique local observation keys across stations, frames and shuffled path slots.
    x['candidate_id']=torch.arange(mask.numel()).reshape_as(mask).masked_fill(~mask,-1)
    x['candidate_count']=mask.sum(-1).int()
    # Distance and velocity cell overlap of retained valid paths, not peak ownership.
    r=lab[...,13]/2
    v=lab[...,15]*cfg.wavelength/2
    flags=[]
    for start in range(0,len(r),8):
        ri,vi=r[start:start+8],v[start:start+8]
        ok=x['label_mask'][start:start+8]
        dv=((vi.unsqueeze(-1)-vi.unsqueeze(-2)+cfg.vmax)%(2*cfg.vmax)-cfg.vmax).abs()
        near=((ri.unsqueeze(-1)-ri.unsqueeze(-2)).abs()<cfg.max_range/cfg.range_bins)
        near &= (dv<2*cfg.vmax/cfg.n_chirps)&ok.unsqueeze(-1)&ok.unsqueeze(-2)
        flags.append(near.sum(-1)>1)
    x['cell_overlap']=torch.cat(flags)
    x['direct_visible']=torch.stack([((lab[...,0]==1)&(lab[...,1]==k)&x['label_mask']).any(-1)
                                    for k in range(scene.K)],-1)
    hidden=~x['direct_visible']
    starts=hidden & ~torch.cat([torch.zeros_like(hidden[:1]),hidden[:-1]])
    ends=hidden & ~torch.cat([hidden[1:],torch.zeros_like(hidden[:1])])
    x['blocked_start']=starts
    x['blocked_end']=ends
    episode=job['episode_id']
    rel=f"episodes/{episode//500:03d}/{episode:06d}.h5"
    meta=dict(rd_precision=precision,rd_peak=peak,job=job,config_hash=tag,bs=scene.bs.cpu().tolist(),trajectory=NAMES[job['kind']],
              planes=scene.metadata()['planes'],snr_ref=scene.snr_ref)
    save_shard(root/rel,x,meta,'lzf')
    with h5py.File(root/rel,'r') as h:
        require(all(h[k].shape==tuple(v.shape) for k,v in x.items()),'write mismatch')
    return dict(**job,rd_precision=precision,rd_peak=peak,config_hash=tag,bytes=(root/rel).stat().st_size,
                detected_by_class=[int((mask&(lab[...,0]==k)).sum()) for k in (1,2,3)],
                shards=[dict(start=0,path=rel,frames=job['frames'])])

def smoke(man):
    torch.manual_seed(0)
    ds=UAVDataset(man,split='train',window=16)
    batch=collate_uav([ds[0],ds[-1]])
    ds.close()
    for name in ('traditional','cnn'):
        model=Traditional() if name=='traditional' else CNNLSTM()
        inputs=batch['inputs'].copy()
        out=model(inputs)
        require(torch.isfinite(out['position']).all(),name)
        if name!='traditional':
            loss=supervised_loss(out,batch['targets'])
            loss.backward()
            require(model.heads.decoder[-1].weight.grad[4:7].abs().sum()>0,'no localization gradient '+name)
            require(torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()),name)
        print('smoke passed:',name,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--seed',type=int,default=113)
    ap.add_argument('--stage',choices=['check','30','300','1000','full'],default='check')
    ap.add_argument('--chunk',type=int,default=8)
    ap.add_argument('--reserve-gib',type=int,default=500)
    ap.add_argument('--mode',choices=['rd','if'],default='if')
    a=ap.parse_args()
    require(a.chunk>0 and a.reserve_gib>=0 and 0<=a.seed<10**8,'bad arguments')
    torch.set_num_threads(2)
    root=a.out.resolve()
    root.mkdir(parents=True,exist_ok=True)
    lock=open(root/'.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    small=a.stage=='check'
    if a.device.startswith('cuda'):
        require(torch.cuda.is_available(), 'CUDA unavailable')
        print(torch.cuda.get_device_name(a.device),flush=True)
    cfg=Config(mode=a.mode,micro_doppler=False,sensor_tile=8,path_tile=4,max_paths=12)
    jobs=plan(a.seed,small)
    n=len(jobs) if small or a.stage=='full' else int(a.stage)
    files=[Path(__file__)]+[BASE/(s+'.py') for s in ('config','radar_torch','scene_torch','dataset_torch','tensor_utils')]
    impl=hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()
    spec=dict(config=cfg.to_dict(),implementation_hash=impl,seed=a.seed,check=small,
              chunk=a.chunk,torch=str(torch.__version__),device_type=torch.device(a.device).type)
    tag=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    pp=root/'plan.json'
    if pp.exists():
        old=json.loads(pp.read_text())
        require(old['config_hash']==tag and old['jobs']==jobs,'plan mismatch: use another output directory')
    else:
        require(not any(p.name!='.lock' for p in root.iterdir()),'output directory not empty')
        atomic_json(pp,dict(**spec,config_hash=tag,jobs=jobs))
    start=time.monotonic()
    written=0
    entries=[]
    for job in jobs[:n]:
        if len(entries)==30 and n>30:
            smoke(dict(root=str(root),episodes=entries,config=cfg.to_dict(),schema_version=SCHEMA_VERSION))
            avg=sum(e['bytes'] for e in entries)/30
            print('30 episode projection GiB for requested stage:',round(avg*n/GIB,2),flush=True)
        i=job['episode_id']
        mark=root/f'ready/{i:06d}.json'
        if mark.exists():
            entry=json.loads(mark.read_text())
            path=root/entry['shards'][0]['path']
            require(entry['config_hash']==tag and entry['episode_id']==i,'wrong entry')
            if path.is_file() and path.stat().st_size==entry['bytes']:
                entries.append(entry)
                continue
        require(shutil.disk_usage(root).free>(a.reserve_gib+1)*GIB,'disk reserve reached')
        for attempt in range(2):
            try:
                entry=make_episode(root,job,cfg,a.device,a.chunk,tag)
                break
            except Exception as exc:
                with (root/'failures.log').open('a') as log: print(i,repr(exc),file=log)
                if attempt: raise
                torch.cuda.empty_cache()
        entries.append(entry)
        atomic_json(mark,entry)
        written+=1
        if written==1 or (i+1)%10==0 or i+1==n:
            sec=(time.monotonic()-start)/written
            print(f'{len(entries)}/{n}  {sec:.2f}s/episode  ETA {(n-len(entries))*sec/3600:.2f}h',flush=True)
    man=make_manifest(root,require_complete=n==len(jobs))
    if n<len(jobs):
        man['episodes']=entries
        man['complete']=False
    smoke(man)
    atomic_json(root/('manifest.json' if n==len(jobs) else f'manifest_{n}.json'),man)
    total=sum(e['bytes'] for e in entries)
    print('stage finished',n,'size GiB',round(total/GIB,3),'projected GiB',round(total/n*len(jobs)/GIB,1))
    print('detected direct/ghost/clutter', [sum(e['detected_by_class'][k] for e in entries) for k in range(3)])

if __name__=='__main__':
    main()
