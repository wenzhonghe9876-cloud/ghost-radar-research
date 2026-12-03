import json
from pathlib import Path
import tempfile
import unittest
import torch
from config import Config,SCHEMA_VERSION
from scene_torch import Scene
from radar_torch import generate_chunk,render_rd
from tensor_utils import cat_chunks
from dataset_torch import UAVDataset,make_loader,save_shard,collate_uav,expand_grid_targets
from evaluate import build_model,supervised_loss
from baselines.traditional import hungarian,measurement
from generate_torch import create_plan

torch.set_num_threads(2)

class PipelineTests(unittest.TestCase):
    def config(self):return Config(range_bins=16,n_chirps=8,max_paths=3)
    def raw(self,level='S1',n=7):return generate_chunk(Scene(level,config=self.config(),duration=1),0,n)
    def episode(self,tensors):return dict(episode_id=0,group_id=0,split='train',tensors=tensors)
    def test_chunk_independence(self):
        s=Scene('S2',config=self.config(),duration=2)
        full=generate_chunk(s,0,5);chunked=cat_chunks([generate_chunk(s,0,2),generate_chunk(s,2,3)])
        for key in full:torch.testing.assert_close(full[key],chunked[key],rtol=1e-5,atol=1e-5)
    def test_all_scenes_and_finite(self):
        for level in ('S0','S1','S2','S3','S4'):
            raw=self.raw(level,1)
            for key,tensor in raw.items():self.assertTrue(torch.isfinite(tensor).all(),(level,key))
            self.assertTrue((raw['grid_labels']<=3).all())
            self.assertTrue((raw['point_cloud'][~raw['point_mask']]==0).all())
    def test_mirror_ground_range(self):
        s=Scene('S0',config=self.config());t=torch.tensor([0.]);g=s.geometry(t);position=s.positions(t)
        expected=position.clone();expected[...,2]*=-1
        torch.testing.assert_close(g['image'][:,:,0,1],expected[:,0,None,:].expand(-1,s.B,-1))
        self.assertTrue(g['valid'][...,1].all())
        expected_r=(expected[:,None,:,:]-s.bs[None,:,None,:]).norm(dim=-1)
        torch.testing.assert_close(g['distance'][...,1],expected_r)
    def test_radar_equation_power(self):
        from radar_torch import build_paths
        s=Scene('S0',config=self.config());p=build_paths(s,torch.tensor([0]));direct=p['class']==1
        torch.testing.assert_close(p['power'][direct],(p['rcs']/p['distance'].pow(4))[direct])
    def test_backends_and_cross_shard_window(self):
        raw=self.raw();mem=UAVDataset(memory=[self.episode(raw)],window=4)
        with tempfile.TemporaryDirectory() as folder:
            for backend in ('pt','h5'):
                shards=[]
                for a,b in ((0,3),(3,7)):
                    name=f'shard_{a}.{backend}';save_shard(Path(folder)/name,{k:v[a:b] for k,v in raw.items()},{})
                    shards.append(dict(path=name,start=a,frames=b-a))
                manifest=dict(schema_version=SCHEMA_VERSION,root=folder,episodes=[dict(episode_id=0,group_id=0,split='train',frames=7,shards=shards)])
                disk=UAVDataset(manifest,window=4)
                for idx in (0,2,3):
                    a,b=mem[idx],disk[idx]
                    for section in ('inputs','targets'):
                        for key in a[section]:self.assertTrue(torch.equal(a[section][key],b[section][key]),(backend,key))
                disk.close()
    def test_variable_shapes_and_grid_fields(self):
        a=UAVDataset(memory=[self.episode(self.raw('S0'))],window=4)[0]
        b=UAVDataset(memory=[self.episode(self.raw('S4'))],window=4)[0]
        batch=collate_uav([a,b]);self.assertEqual(batch['inputs']['bs_mask'].shape,(2,4,12))
        expanded=expand_grid_targets(batch['targets'])
        self.assertEqual(expanded['velocity'].shape,(2,12,150,150,3))
        self.assertTrue((expanded['occupancy'].sum(-1)==1).all())
    def test_label_isolation_and_backprop(self):
        raw=self.raw(n=8);dataset=UAVDataset(memory=[self.episode(raw)],window=4);batch=next(iter(make_loader(dataset,2)))
        original_labels=batch['targets']['labels'].clone()
        for name in ('cnn','pg'):
            batch['targets']['labels']=original_labels.clone()
            torch.manual_seed(1);model=build_model(name).eval();a=model(batch['inputs'])
            loss=supervised_loss(a,batch['targets']);loss.backward()
            self.assertTrue(torch.isfinite(loss));self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            batch['targets']['labels'].zero_();b=model(batch['inputs'])
            torch.testing.assert_close(a['position'],b['position'])
    def test_hungarian_and_jacobian(self):
        cost=torch.tensor([[1.,10.,10.],[10.,1.,10.]])
        self.assertEqual(hungarian(cost).tolist(),[[0,0],[1,1]])
        self.assertEqual(hungarian(cost.T).tolist(),[[0,0],[1,1]])
        x=torch.tensor([100.,120.,80.,2.,-3.,1.],dtype=torch.float64);bs=torch.tensor([0.,0.,10.],dtype=torch.float64)
        _,H=measurement(x,bs);J=torch.autograd.functional.jacobian(lambda v:measurement(v,bs)[0],x)
        torch.testing.assert_close(H,J)
    def test_plan_group_split_and_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            plan=create_plan(folder,['S0','S1'],20,2000,42,self.config(),calibration=True)
            groups={}
            for job in plan['jobs']:groups.setdefault(job['group_id'],[]).append(job)
            for jobs in groups.values():
                self.assertEqual(len({j['split'] for j in jobs}),1);self.assertEqual({j['trajectory'] for j in jobs},{0,1,2,3})
            self.assertTrue({'train','val','test','calibration'}<={j['split'] for j in plan['jobs']})
    def test_if_fft_peak(self):
        cfg=Config(mode='if',range_bins=512,n_chirps=64,micro_doppler=False)
        s=Scene('S0',num_bs=3,num_targets=1,config=cfg)
        shape=(1,3,1);r=torch.full(shape,100.);vr=torch.full(shape,5.)
        p=dict(distance=r,radial=vr,gain=torch.ones(shape,dtype=torch.complex64),snr=torch.full(shape,40.),in_range=torch.ones(shape,dtype=torch.bool),
               rpm=r*0,rotor_radius=r*0,blades=r*0,image=s.bs[None,:,None,:]+torch.tensor([100.,0.,0.]))
        rd=render_rd(p,s,torch.tensor([0]));index=int(rd[0,0].abs().flatten().argmax());ri,di=divmod(index,64)
        self.assertLess(abs(ri*cfg.max_range/512-100),2)
        self.assertLess(abs((di/64*2-1)*cfg.vmax-5),2*cfg.vmax/64)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA hardware not available')
    def test_cuda_generation_and_backward(self):
        s=Scene('S1',device='cuda',config=self.config());raw=generate_chunk(s,0,5)
        dataset=UAVDataset(memory=[self.episode(raw)],window=4);batch=next(iter(make_loader(dataset,1)))
        model=build_model('cnn').cuda();pred=model(batch['inputs']);supervised_loss(pred,batch['targets']).backward()
        self.assertTrue(pred['position'].is_cuda)

if __name__=='__main__':unittest.main()
