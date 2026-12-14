"""S0 environment check and E1 stationary direct path. Python >=3.8, NumPy."""
import argparse
from time import perf_counter
import sys
import platform
import shutil
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("e1_output"))
    parser.add_argument("--fast", action="store_true", help="Reuse identical E1 range spectra")
    parser.add_argument("--uncompressed", action="store_true", help="Store all arrays without ZIP compression")
    args = parser.parse_args()
    print(platform.system(), platform.machine(), sys.version.split()[0],
          "free GiB in cwd", shutil.disk_usage(".").free // 2**30)
    if sys.version_info < (3, 8):
        raise SystemExit("Python >=3.8 required")
    import numpy as np
    print("NumPy", np.__version__)
    if args.check:
        print("S0 PASS (CPU environment only)")
        return
    start = perf_counter()
    s, p = np.array([0.,0.,2.]), np.array([30.,20.,12.])
    c, fc, bw, T, fs, M = 299792458., 77e9, 250e6, 25e-6, 80e6, 64
    N = round(T*fs)
    R = float(np.linalg.norm(p-s))
    tau = 2*R/c
    slope = bw/T
    t = np.arange(N)/fs
    # Analytic complex envelopes. Retain the delayed carrier phase in RX.
    # Only the same-chirp overlap is used. No previous chirp return.
    tx = np.exp(1j*np.pi*slope*t**2)
    rx = (t >= tau)*np.exp(1j*np.pi*slope*(t-tau)**2 - 2j*np.pi*fc*tau)
    beat = tx*rx.conj()
    valid = beat[t>=tau]
    measured = float(np.angle(np.vdot(valid[:-1],valid[1:]))*fs/(2*np.pi))
    frame = np.tile(beat,(M,1))
    if args.fast:
        # E1 constructs identical slow-time rows via tile above.
        spectrum = np.fft.fft(beat*np.hanning(N))
        rd = np.fft.fft(np.broadcast_to(spectrum, frame.shape), axis=0)
    else:
        rd = np.fft.fft2(frame*np.hanning(N))
    rd = np.fft.fftshift(rd, axes=0)
    d,k = map(int,np.unravel_index(np.abs(rd).argmax(),rd.shape))
    dr = c*fs/(2*slope*N)
    pred = slope*tau
    checks = dict(geometry=abs(R-1400**0.5)<1e-10,
                  delay=abs(tau-2*1400**0.5/c)<1e-15,
                  phase_frequency=abs(measured-2496165.121521464)<0.01,
                  range_peak=k==62 and abs(k*dr-R)<=dr/2,
                  static_doppler=d==M//2)
    result = dict(checks=checks,radar_m=s.tolist(),target_m=p.tolist(),
                  c_m_s=c,fc_Hz=fc,B_Hz=bw,T_s=T,fs_Hz=fs,N=N,chirps=M,
                  window="Hann range, rectangular slow time",mix="TX conj(RX)",
                  noise=False,micro_doppler=False,seed=None,overlap=len(valid),
                  R_m=R,L_m=2*R,tau_s=tau,expected_Hz=pred,phase_Hz=measured,
                  bin_Hz=fs/N,peak_bin=k,peak_Hz=k*fs/N,peak_m=k*dr,
                  error_m=k*dr-R,tolerance_m=dr/2,doppler_bin=d-M//2,
                  python=sys.version.split()[0],numpy=np.__version__)
    print("compute_s", perf_counter()-start, "fast", args.fast, "uncompressed", args.uncompressed)
    report = json.dumps(result,indent=2)
    print(report)
    args.out.mkdir(parents=True,exist_ok=False)
    save = np.savez if args.uncompressed else np.savez_compressed
    start = perf_counter()
    save(args.out/"signals.npz",t_s=t,tx=tx,rx=rx,IF=frame,
                        rd=rd,range_m=np.fft.fftfreq(N)*N*dr,
                        doppler_bin=np.arange(M)-M//2)
    (args.out/"report.json").write_text(report,encoding="utf8")
    print("save_s", perf_counter()-start)
    if not all(checks.values()):
        raise SystemExit("E1 FAIL")
    print("E1 PASS",args.out)

if __name__ == "__main__":
    main()
