"""Run with python v11/test_v112.py from the repository root."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import e2_sequence_v112 as gen


def run(root,name,*args):
    path = root/name
    subprocess.run([sys.executable,gen.__file__,'--out',str(path),'--frames','17',*args],check=True)
    cfg = json.loads((path/'manifest.json').read_text())
    all_ids = []
    states = []
    for i in [0,16]:
        with np.load(path/f'obs_{i:06}.npz') as o,np.load(path/f'truth_{i:06}.npz') as t:
            states.append(t['state'])
            assert np.array_equal(o['timestamp_s'],o['frame_id']*.05)
            counts = np.zeros_like(o['candidate_count'])
            f,j = o['frame_station'].T
            np.add.at(counts,(f-i,j),1)
            assert np.array_equal(counts,o['candidate_count'])
            assert not counts[~o['online']].any()
            assert np.array_equal(o['peaks'][:,2],o['roi'][:,4,6])
            all_ids.extend(o['candidate_id'])
            if name in ['offline','empty']:
                assert (o['online']==(name=='empty')).all() and not len(f)
    assert len(set(all_ids))==len(all_ids)==cfg['detections']
    return cfg,np.vstack(states),all_ids


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a,s,ids = run(root,'base')
        b,t,ids2 = run(root,'full','--full')
        assert ids==ids2 and a['run_id']==b['run_id'] and np.array_equal(s,t)
        for frame in [0,16]:
            for site in range(3):
                assert np.array_equal(gen.render(a,frame,site)[0],
                    np.load(root/'full'/f'rd_{frame:06}_{site}.npy'))
        for name,flags in [('noise',['--noise-seed','77']),('empty',['--min-peak','1e12']),
                           ('offline',['--offline-prob','1']),
                           ('layout',['--scene-seed','4','--stations','5','--no-reflection']),
                           ('mixed',['--stations','8','--offline-prob','.5'])]:
            c,u,_ = run(root,name,*flags)
            assert np.array_equal(s,u) and c['split']==a['split']
            assert c['trajectory_id']==a['trajectory_id'] and c['run_id']!=a['run_id']
        d,v,_ = run(root,'new','--trajectory-seed','2')
        assert not np.array_equal(s,v) and a['trajectory_id']!=d['trajectory_id']
        print('V11.2 checks passed')
