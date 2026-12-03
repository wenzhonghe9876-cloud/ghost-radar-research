import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import torch
from config import Config
from dataset_torch import UAVDataset,make_loader
from micro_doppler import prepare_micro_inputs,micro_probability,align_history
from evaluate import build_model,supervised_loss,require_micro_dataset
from baselines.traditional import dbscan_labels
from resume_compatible_plan import migrate

torch.set_num_threads(2)
ROOT=Path(__file__).resolve().parents[1]


def synthetic_inputs(modulated=True):
    N,T,B,P,H,W=1,4,1,1,32,64
    n=torch.arange(W).float()
    signal=torch.polar(torch.ones(W),2*torch.sin(2*torch.pi*5*n/W)) if modulated else torch.ones(W,dtype=torch.complex64)
    doppler=torch.fft.fftshift(torch.fft.fft(signal))
    rd=torch.zeros(N,T,B,2,H,W);rd[:,:,:,0,16]=doppler.real;rd[:,:,:,1,16]=doppler.imag
    pc=torch.zeros(N,T,B,P,12);pc[...,3]=550*.5
    cfg=Config()
    meta=torch.tensor([550,cfg.vmax,cfg.chirp,cfg.wavelength,1.]).expand(N,T,5)
    return dict(rd_data=rd,point_cloud=pc,point_mask=torch.ones(N,T,B,P,dtype=torch.bool),
                bs_mask=torch.ones(N,T,B,dtype=torch.bool),radar_meta=meta)


class AdaptationTests(unittest.TestCase):
    def test_core_generator_byte_identical(self):
        original=json.loads((ROOT/'upstream_fingerprints.json').read_text())
        for name in ('config.py','scene_torch.py','radar_torch.py','tensor_utils.py','generate_torch.py'):
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),original['files'][name],name)
    def test_migration_preserves_jobs_and_seeds(self):
        with tempfile.TemporaryDirectory() as folder:
            plan=json.loads((ROOT/'examples/demo_data/plan.json').read_text())
            original=json.loads((ROOT/'upstream_fingerprints.json').read_text())
            plan['implementation_hash']=original['implementation_hash']
            (Path(folder)/'plan.json').write_text(json.dumps(plan))
            self.assertTrue(migrate(folder));new=json.loads((Path(folder)/'plan.json').read_text())
            self.assertEqual({k:v for k,v in plan.items() if k!='implementation_hash'},
                             {k:v for k,v in new.items() if k!='implementation_hash'})
            self.assertFalse(migrate(folder))
    def test_stft_detects_sidebands_without_labels(self):
        plain=prepare_micro_inputs(synthetic_inputs(False));micro=prepare_micro_inputs(synthetic_inputs(True))
        self.assertLess(float(plain['md_features'][...,0].mean()),.05)
        self.assertGreater(float(micro['md_features'][...,0].mean()),.3)
        self.assertGreater(float(micro_probability(micro['md_features'],micro['md_mask']).mean()),
                           float(micro_probability(plain['md_features'],plain['md_mask']).mean()))
    def test_no_micro_is_explicit_neutral(self):
        x=synthetic_inputs();x['radar_meta']=x['radar_meta'].clone();x['radar_meta'][...,4]=0
        x=prepare_micro_inputs(x);self.assertFalse(x['md_mask'].any());self.assertTrue((x['md_features']==0).all())
        self.assertTrue((micro_probability(x['md_features'],x['md_mask'])==.5).all())
    def test_history_alignment_not_slot_identity(self):
        spectrum=torch.zeros(1,3,1,2,32,8);pc=torch.zeros(1,3,1,2,12)
        for t,order in enumerate(([0,1],[1,0],[0,1])):
            for p,k in enumerate(order):pc[0,t,0,p,0]=k*100;spectrum[0,t,0,p]=k+1
        x=dict(md_spectrum=spectrum,point_cloud=pc,point_mask=torch.ones(1,3,1,2,dtype=torch.bool),
               bs_mask=torch.ones(1,3,1,dtype=torch.bool),md_mask=torch.ones(1,3,1,2,dtype=torch.bool))
        aligned,mask=align_history(x)
        self.assertTrue(mask.all());self.assertTrue((aligned[:,:,:,0]==1).all());self.assertTrue((aligned[:,:,:,1]==2).all())
    def test_dbscan_noise_and_density(self):
        xyz=torch.tensor([[0.,0,0],[.1,0,0],[-.1,0,0],[3.,0,0],[3.1,0,0],[2.9,0,0],[10.,0,0]])
        labels=dbscan_labels(xyz,eps=.3,min_samples=3)
        self.assertEqual(len(labels[:3].unique()),1);self.assertEqual(len(labels[3:6].unique()),1)
        self.assertNotEqual(int(labels[0]),int(labels[3]));self.assertEqual(int(labels[-1]),-1)
    def test_uncertainty_removed_and_lstm_unidirectional(self):
        for name in ('cnn','pg'):
            model=build_model(name)
            self.assertFalse(any('sigma' in n or 'uncertainty' in n for n,_ in model.named_parameters()))
        cnn=build_model('cnn');self.assertFalse(cnn.temporal.bidirectional);self.assertFalse(cnn.micro_lstm.bidirectional)
        pg=build_model('pg');self.assertEqual(len(pg.temporal.layers),4);self.assertEqual(len(pg.spatial.spatial.layers),2)
    def test_loss_does_not_use_sigma(self):
        mask=torch.ones(1,1,1,dtype=torch.bool)
        pred=dict(class_logits=torch.zeros(1,1,1,4,requires_grad=True),position=torch.ones(1,1,1,3,requires_grad=True),
                  velocity=torch.ones(1,1,1,3,requires_grad=True),mask=mask)
        labels=torch.zeros(1,1,1,26);labels[...,0]=1;targets=dict(labels=labels,label_mask=mask)
        a=supervised_loss(pred,targets);dummy=torch.full((1,1,1,3),100.,requires_grad=True)
        pred['log_sigma']=dummy;b=supervised_loss(pred,targets)
        torch.testing.assert_close(a,b);b.backward();self.assertIsNone(dummy.grad)

if __name__=='__main__':unittest.main()
