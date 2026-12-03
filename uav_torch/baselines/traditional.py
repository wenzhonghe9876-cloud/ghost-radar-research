"""Tensor-only multi-station clustering + Hungarian + range/angle/radial-velocity EKF.
The iterative assignment has scalar control flow; it is not a GPU-throughput claim.
"""
import torch
from torch import nn
from micro_doppler import prepare_micro_inputs,micro_probability


def hungarian(cost):
    """Rectangular minimum assignment; no scipy/NumPy round trips."""
    if cost.numel()==0: return torch.empty((0,2),device=cost.device,dtype=torch.long)
    transposed=cost.shape[0]>cost.shape[1]
    a=cost.T if transposed else cost; n,m=a.shape; device=a.device
    u=a.new_zeros(n+1);v=a.new_zeros(m+1);p=torch.zeros(m+1,device=device,dtype=torch.long);way=p.clone()
    for i in range(1,n+1):
        p[0]=i;j0=0;minimum=a.new_full((m+1,),float('inf'));used=torch.zeros(m+1,device=device,dtype=torch.bool)
        while True:
            used[j0]=True;i0=int(p[j0]); current=a[i0-1]-u[i0]-v[1:]
            improve=(~used[1:])&(current<minimum[1:]);minimum[1:]=torch.where(improve,current,minimum[1:]);way[1:]=torch.where(improve,j0,way[1:])
            candidate=minimum[1:].masked_fill(used[1:],float('inf'));delta,j=candidate.min(0);j1=int(j)+1
            indices=used.nonzero().flatten();u[p[indices]]+=delta;v[indices]-=delta;minimum[~used]-=delta;j0=j1
            if int(p[j0])==0: break
        while True:
            j1=int(way[j0]);p[j0]=p[j1];j0=j1
            if j0==0: break
    cols=(p[1:]>0).nonzero().flatten()+1
    pairs=torch.stack([p[cols]-1,cols-1],-1)
    return pairs.flip(-1) if transposed else pairs


def measurement(x,bs):
    d=x[:3]-bs;r=d.norm().clamp_min(1e-5);rho=d[:2].norm().clamp_min(1e-5)
    h=torch.stack([r,torch.atan2(d[1],d[0]),torch.atan2(d[2],rho),(d*x[3:]).sum()/r])
    H=x.new_zeros(4,6);H[0,:3]=d/r;H[1,0]=-d[1]/rho.square();H[1,1]=d[0]/rho.square()
    H[2,:2]=-d[2]*d[:2]/(r.square()*rho);H[2,2]=rho/r.square()
    H[3,:3]=x[3:]/r-(d*x[3:]).sum()*d/r.pow(3);H[3,3:]=d/r
    return h,H



def dbscan_labels(xyz,eps=7.,min_samples=3):
    """Actual DBSCAN: core connectivity, border assignment, -1 noise labels.
    Includes self in min_samples. Border points cannot join two core components.
    """
    n=len(xyz)
    if not n:return torch.empty(0,device=xyz.device,dtype=torch.long)
    distance=torch.cdist(xyz,xyz);adjacency=distance<=eps
    core=adjacency.sum(-1)>=min_samples
    labels=torch.arange(n,device=xyz.device)
    edges=adjacency&core[:,None]&core[None,:]
    for _ in range(n):
        update=labels[None,:].expand(n,n).masked_fill(~edges,n).amin(-1)
        update=torch.where(core,update,labels)
        if torch.equal(update,labels):break
        labels=update
    nearest=distance.masked_fill(~core[None,:],float('inf'))
    value,index=nearest.min(-1)
    return torch.where(core,labels,torch.where(value<=eps,labels[index],-1))


def clusters(points,mask,stations,features,md_mask,radius=7.,min_samples=3):
    b,p=mask.nonzero(as_tuple=True)
    if not len(b):return []
    xyz=points[b,p,:3];labels=dbscan_labels(xyz,radius,min_samples)
    probability=micro_probability(features,md_mask);result=[]
    for group in labels.unique():
        if int(group)<0:continue
        ids=(labels==group).nonzero().flatten();bs=b[ids]
        if bs.unique().numel()<2:continue
        selected=[]
        for station in bs.unique():
            local=ids[bs==station];selected.append(local[points[b[local],p[local],7].argmax()])
        ids=torch.stack(selected);center=xyz[ids].mean(0)
        if not bool(((center[:2]>=0)&(center[:2]<300)).all()&(center[2]>=40)&(center[2]<=310)):continue
        f=features[b[ids],p[ids]];pr=probability[b[ids],p[ids]]
        result.append(dict(center=center,rows=points[b[ids],p[ids]],stations=b[ids],pr=pr,feature=f.mean(0),
                           md_valid=bool(md_mask[b[ids],p[ids]].any())))
    return result


class EKF:
    def __init__(self,stations,dt):
        self.stations=stations;self.tracks=[];self.next_id=0;self.dt=dt
        self.F=torch.eye(6,device=stations.device);self.F[:3,3:]=torch.eye(3,device=stations.device)*dt
        G=torch.cat([torch.eye(3,device=stations.device)*dt*dt/2,torch.eye(3,device=stations.device)*dt],0);self.Q=16*G@G.T
    def step(self,points,mask,features,md_mask):
        groups=clusters(points,mask,self.stations,features,md_mask)
        for tr in self.tracks:tr['x']=self.F@tr['x'];tr['P']=self.F@tr['P']@self.F.T+self.Q;tr['miss']+=1
        pairs=[]
        if self.tracks and groups:
            distance=torch.cdist(torch.stack([tr['x'][:3] for tr in self.tracks]),torch.stack([g['center'] for g in groups]))
            md_cost=torch.cdist(torch.stack([tr['feature'] for tr in self.tracks]),torch.stack([g['feature'] for g in groups]))
            availability=torch.tensor([tr['md_valid'] for tr in self.tracks],device=points.device)[:,None]&torch.tensor([g['md_valid'] for g in groups],device=points.device)[None,:]
            cost=distance+2*md_cost*availability
            pairs=[(int(i),int(j)) for i,j in hungarian(cost.masked_fill(distance>12,1e6)) if distance[i,j]<=12]
        matched={j for _,j in pairs}
        for j,g in enumerate(groups):
            if j in matched:continue
            center,rows,bs=g['center'],g['rows'],g['stations']
            direction=center-self.stations[bs];direction=direction/direction.norm(dim=-1,keepdim=True).clamp_min(.1)
            velocity=torch.linalg.pinv(direction)@rows[:,6] if len(bs)>=3 else center.new_zeros(3)
            self.tracks.append(dict(id=self.next_id,x=torch.cat([center,velocity]),P=torch.diag(center.new_tensor([16.]*3+[25.]*3)),
                                   miss=0,hits=0,feature=g['feature'].clone(),md_valid=g['md_valid'],probability=g['pr'].mean()))
            self.next_id+=1;pairs.append((len(self.tracks)-1,j))
        for i,j in pairs:
            tr=self.tracks[i];g=groups[j];accepted=0
            for row,bs,pr in zip(g['rows'],g['stations'],g['pr']):
                h,H=measurement(tr['x'],self.stations[bs]);residual=row[3:7]-h;residual[1:3]=(residual[1:3]+torch.pi)%(2*torch.pi)-torch.pi
                # Rotor evidence modifies measurement covariance, not truth labels.
                R=torch.diag(row[8:12].square())/(.25+.75*pr)
                P=tr['P'];S=H@P@H.T+R
                if residual@torch.linalg.solve(S,residual)>25:continue
                gain=torch.linalg.solve(S,H@P).T;A=torch.eye(6,device=P.device)-gain@H
                tr['x']=tr['x']+gain@residual;tr['P']=A@P@A.T+gain@R@gain.T
                tr['P']=(tr['P']+tr['P'].T)/2;accepted+=1
            if accepted:
                tr['miss']=0;tr['hits']+=1;tr['feature']=.8*tr['feature']+.2*g['feature']
                tr['probability']=.8*tr['probability']+.2*g['pr'].mean();tr['md_valid']=g['md_valid']
        self.tracks=[tr for tr in self.tracks if tr['miss']<=8]
        return [tr for tr in self.tracks if tr['hits']>=3]


class TraditionalBaseline(nn.Module):
    @torch.no_grad()
    def forward(self,inputs):
        inputs=prepare_micro_inputs(inputs);points=inputs['point_cloud'];N,T,B,P,_=points.shape
        mask=inputs['point_mask'][:,-1]&inputs['bs_mask'][:,-1,:,None]
        position=points[:,-1,...,:3].clone();velocity=torch.zeros_like(position)
        probability=micro_probability(inputs['md_features'][:,-1],inputs['md_mask'][:,-1])
        logits=position.new_full((N,B,P,4),-8.);logits[...,2]=2.
        for n in range(N):
            dt=float(inputs['time'][n,1]-inputs['time'][n,0]) if T>1 else .05
            tracker=EKF(inputs['bs_positions'][n,0],dt);tracks=[]
            for t in range(T):tracks=tracker.step(points[n,t],inputs['point_mask'][n,t],inputs['md_features'][n,t],inputs['md_mask'][n,t])
            if not tracks:continue
            centers=torch.stack([tr['x'][:3] for tr in tracks]);vectors=torch.stack([tr['x'][3:] for tr in tracks])
            scores=torch.stack([tr['probability'] for tr in tracks])
            distance=torch.cdist(position[n].flatten(0,1),centers);value,index=distance.min(-1)
            good=(value.reshape(B,P)<10)&mask[n]
            position[n]=torch.where(good[...,None],centers[index].reshape(B,P,3),position[n])
            velocity[n]=torch.where(good[...,None],vectors[index].reshape(B,P,3),velocity[n])
            pr=.5*(scores[index].reshape(B,P)+probability[n])
            # Combine MD evidence with multistation temporal support; no hard 'no rotor => ghost'.
            true_logit=2*(1-value.reshape(B,P)/10)+torch.logit(pr.clamp(.05,.95))
            logits[n,...,1]=torch.where(good,true_logit,-8.)
            logits[n,...,2]=torch.where(good,-true_logit,2.)
        low=points[:,-1,...,2]<40;logits[...,3]=torch.where(low,3.,-8.)
        return dict(class_logits=logits,position=position,velocity=velocity,mask=mask,micro_probability=probability)
