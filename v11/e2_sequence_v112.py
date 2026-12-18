"""V11.2 pilot. Run python v11/e2_sequence_v112.py --help. See V112.md."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

C, FC, BW, T, FS, M = 299792458., 77e9, 250e6, 25e-6, 80e6, 64
N = round(T*FS)
DR, DV = C/(2*BW), C/(2*FC*M*T)
SITES = np.array([[0,0,2],[65,0,3],[0,60,4],[65,60,2],[32,0,5],
                  [0,30,3],[65,30,4],[32,60,3]], float)



def key(data):
    raw = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def setup(a):
    rng = np.random.default_rng(a.trajectory_seed)
    params = dict(origin=rng.uniform([24,18,10],[36,28,16]).tolist(),
                  speed=float(rng.uniform(2,4)), yaw=float(rng.uniform(-.5,.5)),
                  omega=float(rng.uniform(.2,.45)) if not a.straight else 0.,
                  climb=float(rng.uniform(.5,1.5)))
    layout = SITES + np.random.default_rng(a.scene_seed).uniform(-1,1,SITES.shape)
    family = key(['family',a.trajectory_seed])
    bucket = int(family,16)%10
    return dict(motion=params, trajectory_id=key(params), family_id=family,
                scene_id=key(layout.tolist()), sites_m=layout[:a.stations].tolist(),
                split='train' if bucket<7 else ('val' if bucket<9 else 'test'))


def motion(t, q):
    w, yaw, speed = q['omega'], q['yaw'], q['speed']
    angle = yaw+w*t
    # Stable integral of horizontal velocity including the straight case.
    dist = t*speed*np.sinc(w*t/(2*np.pi))
    mid = yaw+w*t/2
    return (np.array(q['origin'])+[dist*np.cos(mid),dist*np.sin(mid),q['climb']*np.sin(t)],
            np.array([speed*np.cos(angle),speed*np.sin(angle),q['climb']*np.cos(t)]))


def render(cfg, i, j):
    """Stop-and-hop per chirp. Image paths use the same plane on both legs."""
    t = i*cfg["dt_s"]
    p, v = motion(t, cfg["motion"])
    images = [np.array(cfg["sites_m"][j])]
    if cfg["reflect"]:
        ground, wall = np.array(cfg["sites_m"][j]), np.array(cfg["sites_m"][j])
        ground[2] *= -1
        wall[0] = 2*80-wall[0]
        images += [ground, wall]
    delta = p-np.asarray(images)
    r = np.linalg.norm(delta, axis=1)
    vr = delta@v/r
    if np.any(r >= N/2*DR) or np.any(abs(vr) >= M/2*DV) or p[0] >= 80:
        raise ValueError("Outside pilot scene or unambiguous range/velocity")
    fast = np.arange(N)[None, :]/FS
    slow = np.arange(M)[:, None]*T
    rng = np.random.default_rng([cfg["noise_seed"], i, j])
    beat = .08*(rng.normal(size=(M,N))+1j*rng.normal(size=(M,N)))
    for distance, speed, gain in zip(r, vr, [1., .55, .35]):
        tau = 2*(distance+slow*speed)/C
        phase = FC*tau+BW/T*(fast*tau-.5*tau**2)
        beat += gain*(35/distance)**2*(fast >= tau)*np.exp(2j*np.pi*phase)
    spec = np.fft.fft2(beat*np.hanning(N)*np.hanning(M)[:,None])
    rd = np.abs(np.fft.fftshift(spec, axes=0)).astype('float32')
    return rd, np.r_[p,v], np.stack([r,vr], axis=1)


def candidates(rd):
    # Pilot detector: local maxima above 16x median amplitude, positive ranges.
    x = rd[:, :N//2]
    mask = x > 16*np.median(x)
    for a in (-1,0,1):
        for b in (-1,0,1):
            if a or b:
                mask &= x > np.roll(x, (a,b), axis=(0,1))
    mask[:, [0,-1]] = False
    d,k = np.where(mask)
    padded = np.pad(x, ((0,0),(6,6)))
    roi = padded[(d[:,None,None]+np.arange(-4,5)[None,:,None])%M,
                 k[:,None,None]+np.arange(13)[None,None,:]]
    return np.column_stack([d,k,x[d,k]]).astype('float32'), roi


def online(cfg,i,j):
    return np.random.default_rng([cfg['availability_seed'],i,j,112]).random() >= cfg['offline_prob']


def detect(rd,cfg):
    peaks,roi = candidates(rd)
    keep = peaks[:,2] >= cfg['min_peak']
    return peaks[keep],roi[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--frames',type=int,default=24)
    ap.add_argument('--stations',type=int,choices=[3,5,8],default=3)
    for name,default in [('trajectory',1),('scene',1),('noise',42),('availability',0)]:
        ap.add_argument('--'+name+'-seed',type=int,default=default)
    ap.add_argument('--offline-prob',type=float,default=0.)
    ap.add_argument('--min-peak',type=float,default=0.)
    ap.add_argument('--straight',action='store_true')
    ap.add_argument('--no-reflection',action='store_true')
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--replay',type=Path)
    ap.add_argument('--frame',type=int,default=0)
    ap.add_argument('--station',type=int,default=0)
    a = ap.parse_args()
    digest = hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    if a.replay:
        cfg = json.loads((a.replay/'manifest.json').read_text())
        if (cfg['schema']!='v11.2-pilot' or cfg['source']!=digest or
                cfg['numpy']!=np.__version__):
            ap.error('use the matching script and NumPy version')
        i,j = a.frame,a.station
        if not (0<=i<cfg['frames'] and 0<=j<cfg['stations'] and online(cfg,i,j)):
            ap.error('invalid or offline station/frame')
        rd = render(cfg,i,j)[0]
        with a.out.open('xb') as f:
            np.save(f,rd)
        return
    seeds = {k:v for k,v in vars(a).items() if k.endswith('_seed')}
    if (min(seeds.values())<0 or a.frames<1 or not 0<=a.offline_prob<=1 or
            not np.isfinite(a.min_peak) or a.min_peak<0):
        ap.error('invalid seed, frame count, probability or peak threshold')
    cfg = dict(schema='v11.2-pilot',frames=a.frames,stations=a.stations,
               reflect=not a.no_reflection,dt_s=.05,source=digest,numpy=np.__version__,
               python=platform.python_version(),dr_m=DR,dv_m_s=DV,chunk_frames=16,
               offline_prob=a.offline_prob,min_peak=a.min_peak,target_id=0,
               paths=['direct','ground','wall'][:1 if a.no_reflection else 3],
               **seeds,**setup(a))
    cfg['run_id'] = key(cfg)
    cfg['full'] = a.full
    for i in range(a.frames):
        p,_ = motion(i*cfg['dt_s'],cfg['motion'])
        if not (0<p[0]<80 and 0<p[1]<65):
            ap.error('trajectory leaves pilot area at frame %d; shorten run or change seed'%i)
    a.out.mkdir(parents=True,exist_ok=False)
    count = 0
    for start in range(0,a.frames,16):
        frames = np.arange(start,min(start+16,a.frames))
        shape = (len(frames),a.stations)
        valid = np.zeros(shape,bool)
        counts = np.zeros(shape,np.int32)
        ids,det,patches,truth,paths = [],[],[],[],[]
        for row,frame in enumerate(frames):
            i = int(frame)
            for j in range(a.stations):
                rd,state,path = render(cfg,i,j)
                if j==0:
                    truth.append(state)
                paths.append(path)
                valid[row,j] = online(cfg,i,j)
                if not valid[row,j]:
                    continue
                if a.full:
                    np.save(a.out/f'rd_{i:06}_{j}.npy',rd)
                peaks,roi = detect(rd,cfg)
                counts[row,j] = len(peaks)
                ids.extend([(i,j)]*len(peaks))
                det.append(peaks)
                patches.append(roi)
        pairs = np.asarray(ids,dtype=np.int64).reshape(-1,2)
        peaks = np.concatenate(det) if det else np.empty((0,3),np.float32)
        roi = np.concatenate(patches) if patches else np.empty((0,9,13),np.float32)
        # Injective packing within a run: frame, site, Doppler row, range bin.
        cid = ((pairs[:,0]*8+pairs[:,1])*M+peaks[:,0].astype(np.int64))*N+peaks[:,1].astype(np.int64)
        count += len(cid)
        np.savez_compressed(a.out/f'obs_{start:06}.npz',frame_id=frames,
                            timestamp_s=frames*cfg['dt_s'],online=valid,
                            candidate_count=counts,candidate_id=cid,
                            frame_station=pairs,peaks=peaks,roi=roi)
        np.savez_compressed(a.out/f'truth_{start:06}.npz',state=truth,
                            paths=np.array(paths).reshape(*shape,-1,2))
    cfg['detections'] = count
    (a.out/'manifest.json').write_text(json.dumps(cfg,indent=2))
    print(cfg['run_id'],cfg['split'],count,'peaks',a.out)


if __name__ == '__main__':
    main()
