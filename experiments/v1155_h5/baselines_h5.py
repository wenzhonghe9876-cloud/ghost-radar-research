"""Interface-aligned V11.5.4 tracking, residual, and mirror-gate baselines for V11.3.1 HDF5 data.

Fixes all V11.5.3/V11.5.4 interface incompatibilities with the full 33,000-episode HDF5 dataset:
  1. Safely accepts 12-dim HDF5 point clouds (no 12->17-dim pad crash) with fixed or native std.
  2. Reads finite reflector planes directly from EpisodeObs.planes (HDF5 metadata), never re-running Flight().
  3. Unifies B7 training & inference on front51.Tracker by default (fixing the front50/front51 mismatch).
  4. Uses streaming sample extraction with bounded memory for 21,000 x 200-frame training splits.
  5. Supports independently retrained ablations (NoEKF, NoMap, HeightOnly, BlockOnly, MirrorOnly)
     in addition to inference-time counterfactual stress tests (EKFOff, MapOff, MapShift, Always).
  6. Never passes EpisodeGT into any inference function (zero ground-truth leakage).
"""

from __future__ import annotations

import copy
import importlib.util
from multiprocessing import Pool
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
V1153_DIR = REPO_ROOT / "experiments" / "v1153"
if str(V1153_DIR) not in sys.path:
    sys.path.insert(0, str(V1153_DIR))


def _load_v1153_thesis114():
    """Explicitly load experiments/v1153/thesis114.py to avoid collision with uav_torch/thesis114.py."""
    spec = importlib.util.spec_from_file_location("v1153_thesis114", V1153_DIR / "thesis114.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_v1153_thesis114 = _load_v1153_thesis114()
EKF = _v1153_thesis114.EKF

import front50  # noqa: E402
import front51  # noqa: E402
from heads53 import Dual, GRUHead, Head, step as res_step, window as res_window  # noqa: E402
from learn50 import Mix  # noqa: E402
from policy50 import publish as b7_publish  # noqa: E402
from radar_eval import xyz  # noqa: E402
from suite53 import Continuity, fuse as gate53_fuse, gate_net as make_gate53_net, links  # noqa: E402

from h5_adapter import EpisodeGT, EpisodeObs, PlaneTuple, load_episode  # noqa: E402
from metrics_h5 import match_frame  # noqa: E402


def make_gate54_net() -> nn.Module:
    """Exact V11.5.4 Gate54 MLP architecture (8 -> 20 SiLU -> 4), decoupled from generate50."""
    return nn.Sequential(nn.Linear(8, 20), nn.SiLU(), nn.Linear(20, 4))


def gate54_infer(net: nn.Module, x: torch.Tensor, d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact V11.5.4 3-way softmax coordinate correction + publication logit."""
    y = net(x)
    return (y[:, :3].softmax(1)[:, 1:, None] * d).sum(1), y[:, 3]


B1_STD = (0.6, 0.03, 0.03, 1.2)
B2_STD = (0.16, 0.00872665, 0.00872665, 0.25)

# Feature index layout for Gate54 (8 dims):
# [0] q (B7 reliability), [1] age, [2] ekf_available, [3] |prior|, [4] |delta_ekf|,
# [5] ray_block_ratio (hit), [6] mirror_pair_score, [7] below_ground (z < 0)
GATE54_MODES = {
    "Gate54": dict(use_ekf=True, use_map_trigger=True, zero_cols=(), zero_ekf_delta=False),
    "Gate54_NoEKF_retrain": dict(use_ekf=False, use_map_trigger=True, zero_cols=(2, 4), zero_ekf_delta=True),
    "Gate54_NoMap_retrain": dict(use_ekf=True, use_map_trigger=False, zero_cols=(5, 6, 7), zero_ekf_delta=False),
    "Gate54_HeightOnly_retrain": dict(use_ekf=True, use_map_trigger=False, zero_cols=(5, 6), zero_ekf_delta=False),
    "Gate54_BlockOnly_retrain": dict(use_ekf=True, use_map_trigger=True, zero_cols=(6, 7), zero_ekf_delta=False),
    "Gate54_MirrorOnly_retrain": dict(use_ekf=True, use_map_trigger=False, zero_cols=(5, 7), zero_ekf_delta=False),
}


def prepare_ekf_frame(
    p_frame: np.ndarray,
    m_frame: np.ndarray,
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically sort detections by observable 7-D kinematics and prepare 12-D EKF tensor.

    Safely handles both 7-dim legacy point clouds and 12-dim V11.3.1 HDF5 point clouds.
    """
    z = torch.as_tensor(p_frame, dtype=torch.float32)
    mask = torch.as_tensor(m_frame, dtype=torch.bool)
    if z.ndim != 3 or z.shape[-1] < 7:
        raise ValueError(f"Expected point cloud frame [B, P, >=7], got {tuple(z.shape)}")

    # Stable lexicographic sort on the 7 geometric fields to prevent generator slot leakage.
    order = torch.arange(z.size(1), dtype=torch.long).expand(z.shape[:2])
    for k in range(6, -1, -1):
        order = order.gather(1, z[..., k].gather(1, order).argsort(dim=1, stable=True))

    if z.shape[-1] < 12:
        z_full = torch.nn.functional.pad(z, (0, 12 - z.shape[-1]))
    else:
        z_full = z[..., :12].clone()

    if std_override is not None:
        z_full[..., 8:12] = torch.tensor(std_override, dtype=torch.float32)
    elif z.shape[-1] < 12:
        z_full[..., 8:12] = torch.tensor(B1_STD, dtype=torch.float32)

    z_sorted = z_full.gather(1, order[..., None].expand_as(z_full))
    m_sorted = mask.gather(1, order)
    return z_sorted, m_sorted


def run_ekf_episode(
    obs: EpisodeObs,
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
    dt: float = 0.05,
) -> List[Dict[str, object]]:
    """Run B1 or B2 (DBSCAN + Hungarian + EKF) strictly on observable EpisodeObs."""
    tracker = EKF(torch.as_tensor(obs.bs, dtype=torch.float32), dt, geometry_only=True)
    rows: List[Dict[str, object]] = []
    for t in range(obs.frames):
        z, m = prepare_ekf_frame(obs.point_cloud[t], obs.point_mask[t], std_override=std_override)
        tr = tracker.step(z, m)
        rows.append(
            {
                "episode": obs.episode_id,
                "frame": t,
                "pred": [x["x"][:3].tolist() for x in tr],
                "vel": [x["x"][3:].tolist() for x in tr],
                "ids": [int(x["id"]) for x in tr],
                "ekf_active": 1.0,
            }
        )
    return rows


def extract_b7_frontend_episode(
    obs: EpisodeObs,
    frontend: str = "front51",
) -> List[Dict[str, object]]:
    """Run B7 independent multi-station clustering + multi-window least-squares frontend."""
    tracker = front51.Tracker() if frontend == "front51" else front50.Tracker()
    bs_t = torch.as_tensor(obs.bs, dtype=torch.float32)
    rows: List[Dict[str, object]] = []
    for t in range(obs.frames):
        p7 = torch.as_tensor(obs.point_cloud[t, ..., :7], dtype=torch.float32)
        m = torch.as_tensor(obs.point_mask[t], dtype=torch.bool)
        r = tracker.step(p7, m, bs_t)
        rows.append(dict(r, episode=obs.episode_id, frame=t))
    return rows


@torch.inference_mode()
def run_b7_from_frontend(
    front_seq: Sequence[Dict[str, object]],
    mix_net: nn.Module,
    alpha: float = 0.65,
    pub_threshold: float = 0.1,
    coast: int = 8,
) -> List[Dict[str, object]]:
    """Run B7 Mix MLP + publish + Continuity filter on pre-extracted frontend frames."""
    state = Continuity(alpha)
    hist: Dict[int, object] = {}
    rows: List[Dict[str, object]] = []
    for r in front_seq:
        feat = r["feat"]
        if len(feat) > 0:
            d_t, q_t = mix_net(torch.as_tensor(feat, dtype=torch.float32))
            d_np = d_t.cpu().numpy()
            prob = q_t.sigmoid().cpu().numpy()
        else:
            d_np = np.empty((0, 3), dtype=np.float32)
            prob = np.empty((0,), dtype=np.float32)
        z = b7_publish(r, d_np, prob, hist, pub_threshold, coast)
        conf = dict(zip(r["ids"], prob.tolist()))
        out = state.update(dict(z, reliability=[float(conf.get(i, 0.0)) for i in z["ids"]]))
        out["score"] = list(out["reliability"])
        out["ekf_active"] = 0.0
        rows.append(out)
    return rows


@torch.inference_mode()
def run_residual_episode(
    b1_seq: Sequence[Dict[str, object]],
    name: str,
    model_obj,
) -> List[Dict[str, object]]:
    """Run B3 (Ridge), B4 (GRU), B5 (CNN+LSTM), or B6 (Dual) residual correction on B1."""
    out: List[Dict[str, object]] = []
    hist: Dict[int, object] = {}
    for r in b1_seq:
        x = res_window(r, hist) if name == "B6" else res_step(r, hist)
        if len(x) == 0:
            pred = []
        elif name == "B3":
            delta = (x.reshape(-1, 30) @ model_obj).reshape(-1, 3).numpy()
            pred = (xyz(r["pred"]) + delta).tolist()
        else:
            delta = model_obj(x).cpu().numpy()
            pred = (xyz(r["pred"]) + delta).tolist()
        out.append(
            {
                "episode": r["episode"],
                "frame": r["frame"],
                "pred": pred,
                "vel": r["vel"],
                "ids": list(r["ids"]),
                "ekf_active": 1.0,
            }
        )
    return out


@torch.inference_mode()
def run_gate53_episode(
    b1_seq: Sequence[Dict[str, object]],
    b7_seq: Sequence[Dict[str, object]],
    gate53_net: Optional[nn.Module],
) -> List[Dict[str, object]]:
    """Run Mean (gate53_net=None) or legacy Gate53 fusion on B1 + B7."""
    rows: List[Dict[str, object]] = []
    for a, b in zip(b1_seq, b7_seq):
        fused = gate53_fuse(a, b, gate53_net)
        fused["ekf_active"] = 1.0
        rows.append(fused)
    return rows


def geometry_safe(P: np.ndarray, bs: np.ndarray, planes: PlaneTuple) -> np.ndarray:
    """Compute [ray_block_ratio, mirror_pair_score, below_ground] safely for any plane count."""
    if len(P) == 0:
        return np.empty((0, 3), dtype=np.float64)
    o, n, u, v, e = planes
    below_ground = (P[:, 2] < 0.0).astype(np.float64)
    if len(o) == 0:
        return np.stack([np.zeros(len(P)), np.zeros(len(P)), below_ground], axis=1)

    b = np.asarray(bs, dtype=np.float64)
    ray = P[:, None, None, :] - b[None, :, None, :]  # [N, B, 1, 3]
    den = (ray * n[None, None, :, :]).sum(-1)  # [N, B, M]
    t = ((o[None, :, :] - b[:, None, :]) * n[None, :, :]).sum(-1) / np.where(
        np.abs(den) < 1e-8, np.inf, den
    )
    z = b[None, :, None, :] + t[..., None] * ray - o[None, None, :, :]
    hit = (
        (t > 0.0)
        & (t < 1.0)
        & (np.abs((z * u[None, None, :, :]).sum(-1)) < e[None, None, :, 0])
        & (np.abs((z * v[None, None, :, :]).sum(-1)) < e[None, None, :, 1])
    )  # [N, B, M]

    image = P[:, None, :] - 2.0 * ((P[:, None, :] - o[None, :, :]) * n[None, :, :]).sum(
        -1, keepdims=True
    ) * n[None, :, :]
    dist = cdist(image.reshape(-1, 3), P).reshape(len(P), len(o), len(P))
    dist[np.arange(len(P)), :, np.arange(len(P))] = np.inf
    pair = np.exp(-0.5 * (dist.min(-1) / 1.5) ** 2)  # [N, M]

    ray_block = hit.any(axis=2).mean(axis=1)
    mirror_score = (pair * hit.mean(axis=1)).max(axis=1)
    return np.stack([ray_block, mirror_score, below_ground], axis=1)


def shift_vertical_planes(planes: PlaneTuple, shift_m: float = 2.0) -> PlaneTuple:
    """Perturb vertical reflector planes along their normals by shift_m (for MapShift stress test)."""
    o, n, u, v, e = planes
    o2 = o.copy()
    if len(o2) > 0:
        vertical = np.abs(n[:, 2]) < 0.5
        o2[vertical] = o2[vertical] + shift_m * n[vertical]
    return o2, n.copy(), u.copy(), v.copy(), e.copy()


def run_b7_map_rule_episode(
    obs: EpisodeObs,
    b7_seq: Sequence[Dict[str, object]],
    mirror_cut: float = 0.55,
    block_cut: float = 0.50,
    q_guard: float = 0.65,
    map_shift_m: float = 0.0,
) -> List[Dict[str, object]]:
    """E2 equal-information non-neural rule baseline: applies the same map cues to B7 without Gate54 MLP.

    Drops a B7 candidate if:
      - below ground (z < 0), OR
      - mirror_pair_score >= mirror_cut, OR
      - ray_block_ratio >= block_cut AND reliability < q_guard.
    Also emits a continuous rule confidence score in [0, 1] for equal-recall PR sweeps.
    """
    planes = shift_vertical_planes(obs.planes, map_shift_m) if map_shift_m != 0.0 else obs.planes
    rows: List[Dict[str, object]] = []
    for r in b7_seq:
        P = xyz(r["pred"])
        if len(P) == 0:
            rows.append(
                {
                    "episode": r["episode"],
                    "frame": r["frame"],
                    "pred": [],
                    "ids": [],
                    "score": [],
                    "all_pred": [],
                    "all_scores": [],
                    "ekf_active": 0.0,
                }
            )
            continue
        g = geometry_safe(P, obs.bs, planes)
        q = np.asarray(r["reliability"], dtype=np.float64)
        ray_block = g[:, 0]
        mirror_score = g[:, 1]
        below_ground = g[:, 2] > 0.5

        reject = below_ground | (mirror_score >= mirror_cut) | ((ray_block >= block_cut) & (q < q_guard))
        keep = ~reject
        rule_score = np.clip(
            q * (1.0 - below_ground.astype(np.float64)) * (1.0 - mirror_score) * (1.0 - 0.5 * ray_block),
            0.0,
            1.0,
        )
        rows.append(
            {
                "episode": r["episode"],
                "frame": r["frame"],
                "pred": P[keep].tolist(),
                "ids": np.asarray(r["ids"])[keep].tolist(),
                "score": rule_score[keep].tolist(),
                "all_pred": P.tolist(),
                "all_scores": rule_score.tolist(),
                "ekf_active": 0.0,
            }
        )
    return rows


class ConditionalH5:
    """HDF5-aligned conditional EKF + temporal linear extrapolation + mirror/occlusion extractor."""

    def __init__(
        self,
        bs: np.ndarray,
        planes: PlaneTuple,
        std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
        dt: float = 0.05,
        ttl_frames: int = 6,
    ) -> None:
        self.bs = np.asarray(bs, dtype=np.float32)
        self.planes = planes
        self.std_override = std_override
        self.dt = dt
        self.ttl_frames = ttl_frames
        self.h: Dict[int, List[np.ndarray]] = {}
        self.ttl = 0
        self.ekf: Optional[EKF] = None

    def step(
        self,
        b7_row: Dict[str, object],
        p_frame: np.ndarray,
        m_frame: np.ndarray,
        *,
        use_ekf: bool = True,
        use_map_trigger: bool = True,
        force_ekf: bool = False,
        disable_map_feats: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        P = xyz(b7_row["pred"])
        g = np.zeros((len(P), 3), dtype=np.float64) if disable_map_feats else geometry_safe(P, self.bs, self.planes)
        q = np.asarray(b7_row["reliability"], dtype=np.float64)

        if len(P) > 0:
            q_trig = bool(np.any((q < 0.65) & (q > 0.0)))
            m_trig = bool(use_map_trigger and np.any((g[:, 0] > 0.35) & (g[:, 2] == 0.0)))
            trigger = force_ekf or q_trig or m_trig
        else:
            trigger = force_ekf

        if not use_ekf:
            self.ttl = 0
        else:
            self.ttl = self.ttl_frames if trigger else max(self.ttl - 1, 0)

        delta = np.zeros_like(P)
        available = np.zeros(len(P), dtype=np.float64)
        if self.ttl > 0:
            if self.ekf is None:
                self.ekf = EKF(torch.as_tensor(self.bs, dtype=torch.float32), self.dt, geometry_only=True)
            z, m = prepare_ekf_frame(p_frame, m_frame, std_override=self.std_override)
            tr = self.ekf.step(z, m)
            a = {
                "pred": [x["x"][:3].tolist() for x in tr],
                "vel": [x["x"][3:].tolist() for x in tr],
            }
            for i, d, _ in links(a, b7_row):
                delta[i] = d
                available[i] = 1.0
        else:
            self.ekf = None

        history: Dict[int, List[np.ndarray]] = {}
        prior = np.zeros_like(P)
        age = np.zeros(len(P), dtype=np.float64)
        for i, key in enumerate(b7_row["ids"]):
            h = self.h.get(key, [])
            if len(h) >= 3:
                t_arr = np.arange(len(h), dtype=np.float64)
                t_arr -= t_arr.mean()
                h_arr = np.asarray(h, dtype=np.float64)
                prior[i] = (
                    h_arr.mean(axis=0)
                    + ((len(h) + 1.0) / 2.0) * (t_arr @ h_arr) / (t_arr @ t_arr)
                    - P[i]
                )
            history[key] = (h + [P[i]])[-8:]
            age[i] = len(h) / 8.0
        self.h = history

        if len(P) == 0:
            feats = np.empty((0, 8), dtype=np.float32)
            deltas = np.empty((0, 2, 3), dtype=np.float32)
        else:
            feats = np.column_stack(
                [
                    q,
                    age,
                    available,
                    np.linalg.norm(prior, axis=1),
                    np.linalg.norm(delta, axis=1),
                    g,
                ]
            ).clip(0.0, 4.0).astype(np.float32)
            deltas = np.stack([prior.clip(-0.4, 0.4), delta.clip(-0.4, 0.4)], axis=1).astype(np.float32)
        return feats, deltas, int(self.ttl > 0)


def mask_gate54_pack(
    feats: np.ndarray,
    deltas: np.ndarray,
    zero_cols: Sequence[int] = (),
    zero_ekf_delta: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    x = feats.copy()
    d = deltas.copy()
    if len(x) > 0:
        if zero_cols:
            x[:, list(zero_cols)] = 0.0
        if zero_ekf_delta:
            d[:, 1, :] = 0.0
    return x, d


@torch.inference_mode()
def apply_gate54_frame(
    b7_row: Dict[str, object],
    pack: Tuple[np.ndarray, np.ndarray, int],
    net: nn.Module,
    cut: float,
    zero_cols: Sequence[int] = (),
    zero_ekf_delta: bool = False,
) -> Dict[str, object]:
    """Produce Gate54 output for a single frame (strictly without ground truth)."""
    feats, deltas, active = pack
    if len(feats) == 0:
        return {
            "episode": b7_row["episode"],
            "frame": b7_row["frame"],
            "pred": [],
            "ids": [],
            "score": [],
            "all_pred": [],
            "all_scores": [],
            "ekf_active": float(active),
        }

    x, d = mask_gate54_pack(feats, deltas, zero_cols=zero_cols, zero_ekf_delta=zero_ekf_delta)
    dp_t, s_t = gate54_infer(net, torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(d, dtype=torch.float32))
    dp_np = dp_t.cpu().numpy()
    probs = s_t.sigmoid().cpu().numpy()
    all_pred = xyz(b7_row["pred"]) + dp_np
    keep = probs >= cut
    return {
        "episode": b7_row["episode"],
        "frame": b7_row["frame"],
        "pred": all_pred[keep].tolist(),
        "ids": np.asarray(b7_row["ids"])[keep].tolist(),
        "score": probs[keep].tolist(),
        "all_pred": all_pred.tolist(),
        "all_scores": probs.tolist(),
        "ekf_active": float(active),
    }


def extract_gate54_packs_episode(
    obs: EpisodeObs,
    b7_seq: Sequence[Dict[str, object]],
    *,
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
    use_ekf: bool = True,
    use_map_trigger: bool = True,
    force_ekf: bool = False,
    disable_map_feats: bool = False,
    map_shift_m: float = 0.0,
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    planes = shift_vertical_planes(obs.planes, map_shift_m) if map_shift_m != 0.0 else obs.planes
    cond = ConditionalH5(obs.bs, planes, std_override=std_override)
    packs = []
    for t, r in enumerate(b7_seq):
        packs.append(
            cond.step(
                r,
                obs.point_cloud[t],
                obs.point_mask[t],
                use_ekf=use_ekf,
                use_map_trigger=use_map_trigger,
                force_ekf=force_ekf,
                disable_map_feats=disable_map_feats,
            )
        )
    return packs


# ---------------------------------------------------------------------------
# Streaming, memory-bounded training routines
# ---------------------------------------------------------------------------


def _cap_arrays(
    arrays: Tuple[np.ndarray, ...],
    max_samples: int,
    seed: int,
) -> Tuple[np.ndarray, ...]:
    n = len(arrays[0])
    if max_samples <= 0 or n <= max_samples:
        return arrays
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_samples, replace=False)
    return tuple(a[idx] for a in arrays)


def _b7_sample_worker(task: Tuple[Path, Dict[str, object], str]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    torch.set_num_threads(1)
    root, entry, frontend = task
    obs, gt = load_episode(root, entry, load_labels=False)
    seq = extract_b7_frontend_episode(obs, frontend=frontend)
    feats_list: List[np.ndarray] = []
    tgts_list: List[np.ndarray] = []
    labs_list: List[np.ndarray] = []
    for r, truth_t in zip(seq, gt.truth_frames):
        f = r["feat"]
        if len(f) == 0:
            continue
        pred_t = xyz(r["pred"])
        _, _, _, _, _, _, _, p2t = match_frame(truth_t, pred_t, c=5.0, tau=2.0)
        y = np.zeros((len(f), 3), dtype=np.float32)
        m = np.zeros(len(f), dtype=np.float32)
        for j, gt_i in p2t.items():
            y[j] = (truth_t[gt_i] - pred_t[j]).astype(np.float32)
            m[j] = 1.0
        feats_list.append(f.astype(np.float32, copy=False))
        tgts_list.append(y)
        labs_list.append(m)
    if not feats_list:
        return None
    return (
        np.concatenate(feats_list, axis=0),
        np.concatenate(tgts_list, axis=0),
        np.concatenate(labs_list, axis=0),
    )


def collect_b7_samples(
    root: Path,
    entries: Sequence[Dict[str, object]],
    frontend: str = "front51",
    max_samples: int = 300_000,
    seed: int = 54,
    workers: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream episodes from HDF5 and collect bounded (feat, target_delta, is_match) tensors for B7."""
    tasks = [(root, entry, frontend) for entry in entries]
    if workers > 1 and len(tasks) > 1:
        with Pool(processes=min(workers, len(tasks))) as pool:
            results = pool.map(_b7_sample_worker, tasks)
    else:
        results = [_b7_sample_worker(t) for t in tasks]

    valid = [r for r in results if r is not None]
    if not valid:
        raise RuntimeError("No B7 training samples extracted; check dataset split!")

    X = np.concatenate([r[0] for r in valid], axis=0)
    Y = np.concatenate([r[1] for r in valid], axis=0)
    M = np.concatenate([r[2] for r in valid], axis=0)
    X, Y, M = _cap_arrays((X, Y, M), max_samples=max_samples, seed=seed)
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)


def train_b7_mix(
    root: Path,
    train_entries: Sequence[Dict[str, object]],
    val_select_entries: Sequence[Dict[str, object]],
    frontend: str = "front51",
    epochs: int = 25,
    seed: int = 50,
    max_train_samples: int = 300_000,
    device: str = "cpu",
    workers: int = 1,
) -> Tuple[Mix, Dict[str, float]]:
    """Train B7 Mix MLP using unified frontend (front51 by default)."""
    x_tr, y_tr, m_tr = collect_b7_samples(
        root, train_entries, frontend=frontend, max_samples=max_train_samples, seed=seed, workers=workers
    )
    x_va, y_va, m_va = collect_b7_samples(
        root, val_select_entries, frontend=frontend, max_samples=100_000, seed=seed + 1, workers=workers
    )

    dev = torch.device(device)
    torch.manual_seed(seed)
    net = Mix().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    best_score = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    best_rmse = float("nan")

    x_tr_d, y_tr_d, m_tr_d = x_tr.to(dev), y_tr.to(dev), m_tr.to(dev)
    x_va_d, y_va_d, m_va_d = x_va.to(dev), y_va.to(dev), m_va.to(dev)

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(x_tr_d), device=dev)
        for idx in perm.split(256):
            d, q = net(x_tr_d[idx])
            loss = 100.0 * ((d - y_tr_d[idx]).square().sum(1) * m_tr_d[idx]).mean() + (
                nn.functional.binary_cross_entropy_with_logits(q, m_tr_d[idx])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            d_v, q_v = net(x_va_d)
            pos = m_va_d.bool()
            rmse = (
                (d_v[pos] - y_va_d[pos]).square().sum(1).mean().sqrt().item()
                if pos.any()
                else 0.0
            )
            bce = nn.functional.binary_cross_entropy_with_logits(q_v, m_va_d).item()
            score = rmse + 0.02 * bce
            if score < best_score:
                best_score = score
                best_rmse = rmse
                best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    net = net.cpu().eval()
    return net, {"train_samples": int(len(x_tr)), "val_samples": int(len(x_va)), "val_rmse": float(best_rmse)}


def _residual_sample_worker(
    task: Tuple[Path, Dict[str, object], Optional[Tuple[float, float, float, float]]],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    torch.set_num_threads(1)
    root, entry, std_override = task
    obs, gt = load_episode(root, entry, load_labels=False)
    b1_seq = run_ekf_episode(obs, std_override=std_override)
    h10: Dict[int, object] = {}
    h16: Dict[int, object] = {}
    xs10: List[np.ndarray] = []
    ys10: List[np.ndarray] = []
    xs16: List[np.ndarray] = []
    ys16: List[np.ndarray] = []
    for r, truth_t in zip(b1_seq, gt.truth_frames):
        f10 = res_step(r, h10)
        f16 = res_window(r, h16)
        if len(f10) == 0:
            continue
        pred_t = xyz(r["pred"])
        _, _, _, _, _, _, _, p2t = match_frame(truth_t, pred_t, c=5.0, tau=2.0)
        if not p2t:
            continue
        js = list(p2t.keys())
        deltas = np.stack([(truth_t[p2t[j]] - pred_t[j]).astype(np.float32) for j in js], axis=0)
        xs10.append(f10[js].numpy())
        ys10.append(deltas)
        xs16.append(f16[js].numpy())
        ys16.append(deltas)
    if not xs10:
        return None
    return (
        np.concatenate(xs10, axis=0),
        np.concatenate(ys10, axis=0),
        np.concatenate(xs16, axis=0),
        np.concatenate(ys16, axis=0),
    )


def collect_residual_samples(
    root: Path,
    entries: Sequence[Dict[str, object]],
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
    max_samples: int = 300_000,
    seed: int = 53,
    workers: int = 1,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Stream HDF5 episodes through B1 EKF and extract matched residual pairs for B3-B5 and B6."""
    tasks = [(root, entry, std_override) for entry in entries]
    if workers > 1 and len(tasks) > 1:
        with Pool(processes=min(workers, len(tasks))) as pool:
            results = pool.map(_residual_sample_worker, tasks)
    else:
        results = [_residual_sample_worker(t) for t in tasks]

    valid = [r for r in results if r is not None]
    if not valid:
        raise RuntimeError("No matched B1 residual training samples extracted!")

    X10, Y10 = _cap_arrays(
        (np.concatenate([r[0] for r in valid], axis=0), np.concatenate([r[1] for r in valid], axis=0)),
        max_samples=max_samples,
        seed=seed,
    )
    X16, Y16 = _cap_arrays(
        (np.concatenate([r[2] for r in valid], axis=0), np.concatenate([r[3] for r in valid], axis=0)),
        max_samples=max_samples,
        seed=seed,
    )
    return (
        (torch.from_numpy(X10), torch.from_numpy(Y10)),
        (torch.from_numpy(X16), torch.from_numpy(Y16)),
    )


def train_residual_models(
    root: Path,
    train_entries: Sequence[Dict[str, object]],
    val_select_entries: Sequence[Dict[str, object]],
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
    epochs: int = 16,
    seed: int = 53,
    max_train_samples: int = 300_000,
    device: str = "cpu",
    workers: int = 1,
) -> Tuple[Dict[str, object], Dict[str, float]]:
    """Train B3 (Ridge), B4 (GRU), B5 (CNN+LSTM), and B6 (Dual CNN+LSTM) on B1 tracks."""
    (x10_tr, y10_tr), (x16_tr, y16_tr) = collect_residual_samples(
        root, train_entries, std_override=std_override, max_samples=max_train_samples, seed=seed, workers=workers
    )
    (x10_va, y10_va), (x16_va, y16_va) = collect_residual_samples(
        root, val_select_entries, std_override=std_override, max_samples=100_000, seed=seed + 1, workers=workers
    )

    models: Dict[str, object] = {}
    metrics: Dict[str, float] = {"train_samples": int(len(x10_tr)), "val_samples": int(len(x10_va))}

    # B3: Closed-form Ridge regression (lambda = 10)
    z = x10_tr.reshape(-1, 30).to(torch.float64)
    y_flat = y10_tr.reshape(-1).to(torch.float64)
    w_ridge = torch.linalg.solve(z.T @ z + 10.0 * torch.eye(30, dtype=torch.float64), z.T @ y_flat).float()
    models["B3"] = w_ridge
    b3_va_pred = (x10_va.reshape(-1, 30) @ w_ridge).reshape(-1, 3)
    metrics["B3_val_rmse"] = float((b3_va_pred - y10_va).square().sum(-1).mean().sqrt().item())

    dev = torch.device(device)
    specs = [
        ("B4", GRUHead, x10_tr, y10_tr, x10_va, y10_va),
        ("B5", Head, x10_tr, y10_tr, x10_va, y10_va),
        ("B6", Dual, x16_tr, y16_tr, x16_va, y16_va),
    ]
    for name, cls, xtr, ytr, xva, yva in specs:
        torch.manual_seed(seed)
        net = cls().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        best = float("inf")
        best_state = copy.deepcopy(net.state_dict())
        xtr_d, ytr_d = xtr.to(dev), ytr.to(dev)
        xva_d, yva_d = xva.to(dev), yva.to(dev)
        for _ in range(epochs):
            net.train()
            for idx in torch.randperm(len(xtr_d), device=dev).split(256):
                loss = nn.functional.smooth_l1_loss(net(xtr_d[idx]), ytr_d[idx], beta=0.12)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                score = (net(xva_d) - yva_d).square().sum(-1).mean().sqrt().item()
                if score < best:
                    best = score
                    best_state = copy.deepcopy(net.state_dict())
        net.load_state_dict(best_state)
        models[name] = net.cpu().eval()
        metrics[f"{name}_val_rmse"] = float(best)
    return models, metrics


def _gate53_sample_worker(
    task: Tuple[Path, Dict[str, object], Dict[str, torch.Tensor], str, Optional[Tuple[float, float, float, float]]],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    torch.set_num_threads(1)
    root, entry, mix_state, frontend, std_override = task
    mix_net = Mix()
    mix_net.load_state_dict(mix_state)
    mix_net.eval()

    obs, gt = load_episode(root, entry, load_labels=False)
    b1_seq = run_ekf_episode(obs, std_override=std_override)
    b7_front = extract_b7_frontend_episode(obs, frontend=frontend)
    b7_seq = run_b7_from_frontend(b7_front, mix_net, alpha=0.65)

    ds_list: List[np.ndarray] = []
    xs_list: List[np.ndarray] = []
    ys_list: List[np.ndarray] = []
    for a, b, truth_t in zip(b1_seq, b7_seq, gt.truth_frames):
        pred_b = xyz(b["pred"])
        _, _, _, _, _, _, _, p2t = match_frame(truth_t, pred_b, c=5.0, tau=2.0)
        for j, d, f in links(a, b):
            if j in p2t:
                ds_list.append(d.astype(np.float32))
                xs_list.append(np.asarray(f, dtype=np.float32))
                ys_list.append((truth_t[p2t[j]] - pred_b[j]).astype(np.float32))
    if not xs_list:
        return None
    return np.stack(ds_list), np.stack(xs_list), np.stack(ys_list)


def train_gate53(
    root: Path,
    cal_entries: Sequence[Dict[str, object]],
    mix_net: nn.Module,
    frontend: str = "front51",
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
    epochs: int = 150,
    seed: int = 53,
    workers: int = 1,
) -> nn.Module:
    """Calibrate legacy Gate53 (6-feature EKF fusion weight) on val_cal."""
    mix_state = {k: v.detach().cpu() for k, v in mix_net.state_dict().items()}
    tasks = [(root, entry, mix_state, frontend, std_override) for entry in cal_entries]
    if workers > 1 and len(tasks) > 1:
        with Pool(processes=min(workers, len(tasks))) as pool:
            results = pool.map(_gate53_sample_worker, tasks)
    else:
        results = [_gate53_sample_worker(t) for t in tasks]

    valid = [r for r in results if r is not None]
    torch.manual_seed(seed)
    net = make_gate53_net()
    if not valid:
        return net.eval()

    d_t = torch.from_numpy(np.concatenate([r[0] for r in valid], axis=0))
    x_t = torch.from_numpy(np.concatenate([r[1] for r in valid], axis=0))
    y_t = torch.from_numpy(np.concatenate([r[2] for r in valid], axis=0))
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(epochs):
        loss = (net(x_t) * d_t - y_t).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def _gate54_sample_worker(
    task: Tuple[Path, Dict[str, object], Dict[str, torch.Tensor], float, str, str, Optional[Tuple[float, float, float, float]]],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    torch.set_num_threads(1)
    root, entry, mix_state, alpha, mode_name, frontend, std_override = task
    spec = GATE54_MODES[mode_name]
    mix_net = Mix()
    mix_net.load_state_dict(mix_state)
    mix_net.eval()

    obs, gt = load_episode(root, entry, load_labels=False)
    b7_front = extract_b7_frontend_episode(obs, frontend=frontend)
    b7_seq = run_b7_from_frontend(b7_front, mix_net, alpha=alpha)
    packs = extract_gate54_packs_episode(
        obs,
        b7_seq,
        std_override=std_override,
        use_ekf=bool(spec["use_ekf"]),
        use_map_trigger=bool(spec["use_map_trigger"]),
        disable_map_feats=(mode_name == "Gate54_NoMap_retrain"),
    )
    feats_list: List[np.ndarray] = []
    deltas_list: List[np.ndarray] = []
    tgts_list: List[np.ndarray] = []
    labs_list: List[np.ndarray] = []
    for r, (fx, dx, _), truth_t in zip(b7_seq, packs, gt.truth_frames):
        if len(fx) == 0:
            continue
        fx_m, dx_m = mask_gate54_pack(
            fx,
            dx,
            zero_cols=spec["zero_cols"],
            zero_ekf_delta=bool(spec["zero_ekf_delta"]),
        )
        pred_t = xyz(r["pred"])
        _, _, _, _, _, _, _, p2t = match_frame(truth_t, pred_t, c=5.0, tau=2.0)
        y = np.zeros((len(fx_m), 3), dtype=np.float32)
        l = np.zeros(len(fx_m), dtype=np.float32)
        for i, gt_i in p2t.items():
            y[i] = (truth_t[gt_i] - pred_t[i]).astype(np.float32)
            l[i] = 1.0
        feats_list.append(fx_m)
        deltas_list.append(dx_m)
        tgts_list.append(y)
        labs_list.append(l)
    if not feats_list:
        return None
    return (
        np.concatenate(feats_list, axis=0),
        np.concatenate(deltas_list, axis=0),
        np.concatenate(tgts_list, axis=0),
        np.concatenate(labs_list, axis=0),
    )


def collect_gate54_samples(
    root: Path,
    entries: Sequence[Dict[str, object]],
    mix_net: nn.Module,
    alpha: float,
    mode_name: str = "Gate54",
    frontend: str = "front51",
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
    max_samples: int = 300_000,
    seed: int = 54,
    workers: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream val_cal episodes to extract (feats, deltas, target_delta, is_match) for Gate54 or ablation."""
    mix_state = {k: v.detach().cpu() for k, v in mix_net.state_dict().items()}
    tasks = [(root, entry, mix_state, alpha, mode_name, frontend, std_override) for entry in entries]
    if workers > 1 and len(tasks) > 1:
        with Pool(processes=min(workers, len(tasks))) as pool:
            results = pool.map(_gate54_sample_worker, tasks)
    else:
        results = [_gate54_sample_worker(t) for t in tasks]

    valid = [r for r in results if r is not None]
    if not valid:
        raise RuntimeError(f"No calibration samples extracted for {mode_name}")

    X = np.concatenate([r[0] for r in valid], axis=0)
    D = np.concatenate([r[1] for r in valid], axis=0)
    Y = np.concatenate([r[2] for r in valid], axis=0)
    L = np.concatenate([r[3] for r in valid], axis=0)
    X, D, Y, L = _cap_arrays((X, D, Y, L), max_samples=max_samples, seed=seed)
    return torch.from_numpy(X), torch.from_numpy(D), torch.from_numpy(Y), torch.from_numpy(L)


def load_models_from_dir(
    ckpt_dir: Path,
    alpha: float,
    load_retrained: bool = True,
) -> Tuple[Dict[str, object], List[str]]:
    """Load frozen checkpoints from a prior training run for resumable evaluation."""
    ckpt_dir = Path(ckpt_dir)
    models: Dict[str, object] = {}

    mix = Mix()
    mix.load_state_dict(torch.load(ckpt_dir / "b7_mix.pt", map_location="cpu", weights_only=True))
    models["B7_mix"] = mix.eval()

    models["B3"] = torch.load(ckpt_dir / "B3.pt", map_location="cpu", weights_only=True)
    for name, cls in (("B4", GRUHead), ("B5", Head), ("B6", Dual)):
        net = cls()
        net.load_state_dict(torch.load(ckpt_dir / f"{name}.pt", map_location="cpu", weights_only=True))
        models[name] = net.eval()

    g53 = make_gate53_net()
    g53.load_state_dict(torch.load(ckpt_dir / "gate53.pt", map_location="cpu", weights_only=True))
    models["Gate53"] = g53.eval()

    g54 = make_gate54_net()
    g54_path = ckpt_dir / f"gate54_alpha{alpha}.pt"
    if not g54_path.is_file():
        candidates = sorted(ckpt_dir.glob("gate54_alpha*.pt"))
        if not candidates:
            raise FileNotFoundError(f"No gate54 checkpoint found in {ckpt_dir}")
        g54_path = candidates[0]
    g54.load_state_dict(torch.load(g54_path, map_location="cpu", weights_only=True))
    models["Gate54"] = g54.eval()

    retrain_modes: List[str] = []
    if load_retrained:
        for m_name in GATE54_MODES:
            if m_name == "Gate54":
                continue
            p = ckpt_dir / f"{m_name}.pt"
            if p.is_file():
                net = make_gate54_net()
                net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
                models[m_name] = net.eval()
                retrain_modes.append(m_name)
    return models, retrain_modes


def fit_gate54_net(
    x: torch.Tensor,
    d: torch.Tensor,
    y: torch.Tensor,
    l: torch.Tensor,
    epochs: int = 100,
    seed: int = 54,
    device: str = "cpu",
) -> nn.Module:
    dev = torch.device(device)
    torch.manual_seed(seed)
    net = make_gate54_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.012)
    x_d, d_d, y_d, l_d = x.to(dev), d.to(dev), y.to(dev), l.to(dev)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(x_d), device=dev).split(256):
            dp, s = gate54_infer(net, x_d[idx], d_d[idx])
            loss = 40.0 * ((dp - y_d[idx]).square().sum(1) * l_d[idx]).mean() + (
                nn.functional.binary_cross_entropy_with_logits(s, l_d[idx])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.cpu().eval()


@torch.inference_mode()
def measure_live_latency(
    root: Path,
    entries: Sequence[Dict[str, object]],
    models: Dict[str, object],
    alpha: float,
    cut: float,
    frontend: str = "front51",
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
    max_episodes: int = 5,
) -> List[Dict[str, object]]:
    """Measure real batch=1 frame-by-frame CPU wall-clock latency across representative episodes."""
    # Pick up to 1 episode per environment
    picked: List[Dict[str, object]] = []
    seen_env = set()
    for e in entries:
        env = str(e.get("environment", "unknown"))
        if env not in seen_env:
            picked.append(e)
            seen_env.add(env)
        if len(picked) >= max_episodes:
            break
    if not picked:
        return []

    mix_net: nn.Module = models["B7_mix"]
    b5_net: nn.Module = models["B5"]
    gate53_net: nn.Module = models["Gate53"]
    gate54_net: nn.Module = models["Gate54"]
    noekf_net: Optional[nn.Module] = models.get("Gate54_NoEKF_retrain")

    timings: Dict[str, List[float]] = {
        "B1": [],
        "B5": [],
        "B7": [],
        "B7_MapRule": [],
        "Gate53": [],
        "Gate54": [],
    }
    if noekf_net is not None:
        timings["Gate54_NoEKF_retrain"] = []

    gate54_duty: List[int] = []

    for entry in picked:
        obs, _ = load_episode(root, entry, load_labels=False)
        bs_t = torch.as_tensor(obs.bs, dtype=torch.float32)

        ekf_b1 = EKF(bs_t, 0.05, geometry_only=True)
        b5_hist: Dict[int, object] = {}

        b7_tr = front51.Tracker() if frontend == "front51" else front50.Tracker()
        b7_pub_hist: Dict[int, object] = {}
        b7_cont = Continuity(alpha)

        cond54 = ConditionalH5(obs.bs, obs.planes, std_override=std_override)
        cond_noekf = ConditionalH5(obs.bs, obs.planes, std_override=std_override)

        for t in range(obs.frames):
            p_t = obs.point_cloud[t]
            m_t = obs.point_mask[t]

            # B1
            t0 = time.perf_counter()
            z_ekf, m_ekf = prepare_ekf_frame(p_t, m_t, std_override=std_override)
            tr = ekf_b1.step(z_ekf, m_ekf)
            a_row = {
                "episode": obs.episode_id,
                "frame": t,
                "ids": [int(v["id"]) for v in tr],
                "pred": [v["x"][:3].tolist() for v in tr],
                "vel": [v["x"][3:].tolist() for v in tr],
            }
            t1 = time.perf_counter()
            timings["B1"].append((t1 - t0) * 1000.0)

            # B5 (B1 + residual CNN-LSTM)
            x_b5 = res_step(a_row, b5_hist)
            if len(x_b5) > 0:
                _ = b5_net(x_b5)
            t2 = time.perf_counter()
            timings["B5"].append((t2 - t0) * 1000.0)

            # B7
            t3 = time.perf_counter()
            p7_t = torch.as_tensor(p_t[..., :7], dtype=torch.float32)
            m_bool = torch.as_tensor(m_t, dtype=torch.bool)
            r_b7 = b7_tr.step(p7_t, m_bool, bs_t)
            if len(r_b7["feat"]) > 0:
                d_b7, q_b7 = mix_net(torch.as_tensor(r_b7["feat"], dtype=torch.float32))
                d_np = d_b7.cpu().numpy()
                prob = q_b7.sigmoid().cpu().numpy()
            else:
                d_np = np.empty((0, 3), dtype=np.float32)
                prob = np.empty((0,), dtype=np.float32)
            z_pub = b7_publish(r_b7, d_np, prob, b7_pub_hist, 0.1, 8)
            conf = dict(zip(r_b7["ids"], prob.tolist()))
            b7_out = b7_cont.update(dict(z_pub, reliability=[float(conf.get(i, 0.0)) for i in z_pub["ids"]]))
            b7_out["episode"] = obs.episode_id
            b7_out["frame"] = t
            t4 = time.perf_counter()
            b7_ms = (t4 - t3) * 1000.0
            timings["B7"].append(b7_ms)

            # B7_MapRule (B7 + map geometry rule only)
            t_mr0 = time.perf_counter()
            P_b7 = xyz(b7_out["pred"])
            if len(P_b7) > 0:
                _ = geometry_safe(P_b7, obs.bs, obs.planes)
            t_mr1 = time.perf_counter()
            timings["B7_MapRule"].append(b7_ms + (t_mr1 - t_mr0) * 1000.0)

            # Gate53 (B1 + B7 + fuse)
            t5 = time.perf_counter()
            _ = gate53_fuse(a_row, b7_out, gate53_net)
            t6 = time.perf_counter()
            timings["Gate53"].append((t1 - t0 + t4 - t3 + t6 - t5) * 1000.0)

            # Gate54 (B7 + conditional EKF + mirror geometry + gate net)
            t7 = time.perf_counter()
            pack54 = cond54.step(b7_out, p_t, m_t, use_ekf=True, use_map_trigger=True)
            _ = apply_gate54_frame(b7_out, pack54, gate54_net, cut)
            t8 = time.perf_counter()
            gate54_duty.append(pack54[2])
            timings["Gate54"].append(b7_ms + (t8 - t7) * 1000.0)

            # Gate54_NoEKF_retrain (B7 + mirror geometry only, zero EKF overhead)
            if noekf_net is not None:
                t9 = time.perf_counter()
                pack_ne = cond_noekf.step(b7_out, p_t, m_t, use_ekf=False, use_map_trigger=True)
                _ = apply_gate54_frame(
                    b7_out,
                    pack_ne,
                    noekf_net,
                    cut,
                    zero_cols=(2, 4),
                    zero_ekf_delta=True,
                )
                t10 = time.perf_counter()
                timings["Gate54_NoEKF_retrain"].append(b7_ms + (t10 - t9) * 1000.0)

    report: List[Dict[str, object]] = []
    for method, vals in timings.items():
        arr = np.asarray(vals, dtype=np.float64)
        duty_val = (
            float(np.mean(gate54_duty))
            if method == "Gate54"
            else (1.0 if method in ("B1", "B5", "Gate53") else 0.0)
        )
        report.append(
            {
                "method": method,
                "episodes": len(picked),
                "frames": int(len(arr)),
                "ekf_duty": duty_val,
                "mean_ms": float(np.mean(arr)),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
                "over50_count": int(np.sum(arr > 50.0)),
                "over50_rate": float(np.mean(arr > 50.0)),
            }
        )
    return report
