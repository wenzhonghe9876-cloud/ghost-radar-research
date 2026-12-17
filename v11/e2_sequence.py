"""V11.1 pilot. Python 3.8+, NumPy. One UAV, ideal planar reflections.
Run: python v11/e2_sequence.py --out pilot
Replay: python v11/e2_sequence.py --replay pilot --frame 2 --station 0 --out frame.npy
"""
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


def motion(t, turn):
    w = .35
    if turn:
        return (np.array([30+10*np.sin(w*t),30-10*np.cos(w*t),12+np.sin(t)]),
                np.array([10*w*np.cos(w*t),10*w*np.sin(w*t),np.cos(t)]))
    return np.array([30+3*t,20+t,12+.2*t]), np.array([3.,1.,.2])


def render(cfg, i, j):
    """Stop-and-hop per chirp. Image paths use the same plane on both legs."""
    t = i*cfg["dt_s"]
    p, v = motion(t, cfg["turn"])
    images = [SITES[j].copy()]
    if cfg["reflect"]:
        ground, wall = SITES[j].copy(), SITES[j].copy()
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
    rng = np.random.default_rng([cfg["seed"], i, j])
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--frames', type=int, default=24)
    ap.add_argument('--stations', type=int, choices=[3,5,8], default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--straight', action='store_true')
    ap.add_argument('--no-reflection', action='store_true')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--replay', type=Path)
    ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--station', type=int, default=0)
    a = ap.parse_args()
    digest = hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    if a.replay:
        cfg = json.loads((a.replay/'manifest.json').read_text())
        if cfg['source'] != digest or cfg['numpy'] != np.__version__:
            raise ValueError("Use original script and NumPy version")
        if not (0 <= a.frame < cfg['frames'] and 0 <= a.station < cfg['stations']):
            ap.error('invalid frame or station')
        rd = render(cfg,a.frame,a.station)[0]
        with a.out.open('xb') as f:
            np.save(f,rd)
        return
    if a.frames < 1 or a.seed < 0:
        ap.error('frames must be positive and seed nonnegative')
    root = a.out
    root.mkdir(parents=True, exist_ok=False)
    cfg = dict(schema='v11.1-pilot', frames=a.frames, stations=a.stations,
               seed=a.seed, dt_s=.05, turn=not a.straight, reflect=not a.no_reflection,
               source=digest, numpy=np.__version__, python=platform.python_version(),
               sites_m=SITES[:a.stations].tolist(), dr_m=DR, dv_m_s=DV,
               full=a.full, chunk_frames=16, paths=['direct','ground','wall'][:3 if not a.no_reflection else 1])
    count = 0
    for start in range(0,a.frames,16):
        ids, det, patches, truth, paths = [],[],[],[],[]
        for i in range(start,min(start+16,a.frames)):
            for j in range(a.stations):
                rd, state, path = render(cfg,i,j)
                if a.full:
                    np.save(root/f'rd_{i:06}_{j}.npy',rd)
                if j == 0:
                    truth.append(state)
                paths.append(path)
                peaks,roi = candidates(rd)
                ids.extend([(i,j)]*len(peaks))
                det.append(peaks)
                patches.append(roi)
                count += len(peaks)
        np.savez_compressed(root/f'obs_{start:06}.npz',
                            frame_station=np.asarray(ids,dtype='int32').reshape(-1,2),
                            peaks=np.concatenate(det), roi=np.concatenate(patches))
        np.savez_compressed(root/f'truth_{start:06}.npz', state=truth,
                            paths=np.array(paths).reshape(len(truth),a.stations,-1,2))
    cfg['detections'] = count
    (root/'manifest.json').write_text(json.dumps(cfg,indent=2))
    print(root, count, 'peaks, bytes:',sum(p.stat().st_size for p in root.iterdir()))


if __name__ == '__main__':
    main()
