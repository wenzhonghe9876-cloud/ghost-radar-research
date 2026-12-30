"""Read-only HDF5 dataset adapter aligning V11.5.4 baselines with the V11.3.1 dataset.

Strictly separates observable inference inputs (EpisodeObs) from evaluation/training
ground truth (EpisodeGT), validates zero group_id leakage across splits, and reads
finite reflector planes directly from HDF5 metadata without re-running the simulator.
"""

from __future__ import annotations

import collections
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UAV_TORCH_DIR = REPO_ROOT / "uav_torch"
if str(UAV_TORCH_DIR) not in sys.path:
    sys.path.insert(0, str(UAV_TORCH_DIR))

from check114 import bind as strict_bind  # noqa: E402


PlaneTuple = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class EpisodeObs:
    """Inference-time observable data only. Never contains ground-truth target states."""

    episode_id: int
    group_id: int
    split: str
    environment: str
    bs_count: int
    target_count: int
    frames: int
    point_cloud: np.ndarray  # [T, B, P, C], C=12 in v1131_if (or 7 in legacy)
    point_mask: np.ndarray  # [T, B, P], bool
    bs: np.ndarray  # [B, 3], float32
    planes: PlaneTuple  # (o, n, u, v, extent), each float64
    metadata: Dict[str, object]


@dataclass(frozen=True)
class EpisodeGT:
    """Training/evaluation-only ground truth. Must never be passed to inference models."""

    episode_id: int
    truth_frames: List[np.ndarray]  # length T, each [K_t, 3] float64
    labels: Optional[np.ndarray] = None  # [T, B, P, L] float32 (col 0: 1=direct,2=ghost,3=clutter)
    direct_visible: Optional[np.ndarray] = None  # [T, K] bool


def bind_manifest(root: str | Path, allow_incomplete: bool = False) -> Dict[str, object]:
    """Read-only binding of a V11.3.1 manifest directory with group-leakage checks."""
    root_path = Path(root).resolve(strict=True)
    if not allow_incomplete:
        return strict_bind(root_path)

    manifest_path = root_path / "manifest.json"
    if not manifest_path.is_file():
        candidates = sorted(root_path.glob("manifest*.json"))
        if not candidates:
            raise FileNotFoundError(f"No manifest*.json found under {root_path}")
        manifest_path = candidates[-1]

    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = man.get("episodes", [])
    if not items:
        raise ValueError(f"Empty episode list in {manifest_path}")

    seen_eps = set()
    groups: Dict[int, str] = {}
    for e in items:
        eid = e["episode_id"]
        if eid in seen_eps or e["config_hash"] != man["config_hash"]:
            raise ValueError(f"Duplicate or mismatched episode: {eid}")
        seen_eps.add(eid)
        gid = e["group_id"]
        if groups.setdefault(gid, e["split"]) != e["split"]:
            raise ValueError(f"Group {gid} crosses splits")
        cursor = 0
        for shard in e["shards"]:
            path = (root_path / shard["path"]).resolve(strict=True)
            if not path.is_relative_to(root_path) or not path.is_file() or shard["start"] != cursor:
                raise ValueError(f"Invalid shard {path} for episode {eid}")
            cursor += shard["frames"]
        if cursor != e["frames"]:
            raise ValueError(f"Incomplete frame count for episode {eid}")
    return dict(man, root=str(root_path))


def _stratum_key(ep: Dict[str, object]) -> Tuple[object, ...]:
    return (
        str(ep.get("environment", "unknown")),
        int(ep.get("bs", 0)),
        int(ep.get("targets", 0)),
    )


def select_stratified_episodes(
    episodes: Sequence[Dict[str, object]],
    max_episodes: int = 0,
    seed: int = 54,
) -> List[Dict[str, object]]:
    """Deterministically select up to max_episodes balanced across (environment, bs, targets).

    When max_episodes <= 0 or >= len(episodes), returns all episodes sorted by episode_id.
    """
    ordered = sorted(episodes, key=lambda e: int(e["episode_id"]))
    if max_episodes <= 0 or max_episodes >= len(ordered):
        return ordered

    rng = np.random.default_rng(seed)
    buckets: Dict[Tuple[object, ...], List[Dict[str, object]]] = collections.defaultdict(list)
    for ep in ordered:
        buckets[_stratum_key(ep)].append(ep)

    keys = sorted(buckets.keys())
    for k in keys:
        idx = rng.permutation(len(buckets[k]))
        buckets[k] = [buckets[k][i] for i in idx]

    selected: List[Dict[str, object]] = []
    pos = {k: 0 for k in keys}
    while len(selected) < max_episodes:
        progressed = False
        for k in keys:
            if pos[k] < len(buckets[k]):
                selected.append(buckets[k][pos[k]])
                pos[k] += 1
                progressed = True
                if len(selected) >= max_episodes:
                    break
        if not progressed:
            break
    return sorted(selected, key=lambda e: int(e["episode_id"]))


def partition_val_episodes(
    val_episodes: Sequence[Dict[str, object]],
    seed: int = 54,
    ratios: Tuple[float, float, float] = (0.50, 0.35, 0.15),
) -> Dict[str, List[Dict[str, object]]]:
    """Deterministically split `val` by group_id into (val_select, val_cal, val_dev).

    Guarantees zero group_id overlap across the three validation roles:
      - val_select: model checkpoint selection for B3-B7
      - val_cal: calibration/training of Gate53 & Gate54 (and retrained ablations)
      - val_dev: threshold & continuity alpha selection (never touches test/ood)
    """
    by_group: Dict[int, List[Dict[str, object]]] = collections.defaultdict(list)
    for ep in val_episodes:
        by_group[int(ep["group_id"])].append(ep)

    # Stratify groups by primary environment of the group
    env_groups: Dict[str, List[int]] = collections.defaultdict(list)
    for gid in sorted(by_group.keys()):
        env = str(by_group[gid][0].get("environment", "unknown"))
        env_groups[env].append(gid)

    rng = np.random.default_rng(seed)
    sel_gids: List[int] = []
    cal_gids: List[int] = []
    dev_gids: List[int] = []

    r_sel, r_cal, _ = ratios
    for env in sorted(env_groups.keys()):
        gids = list(env_groups[env])
        perm = rng.permutation(len(gids))
        gids = [gids[i] for i in perm]
        n = len(gids)
        if n == 1:
            sel_gids.extend(gids)
        elif n == 2:
            sel_gids.append(gids[0])
            cal_gids.append(gids[1])
        else:
            n_sel = max(1, int(round(n * r_sel)))
            n_cal = max(1, int(round(n * r_cal)))
            if n_sel + n_cal >= n:
                n_cal = max(1, n - n_sel - 1)
                if n_sel + n_cal >= n:
                    n_sel = max(1, n - 2)
                    n_cal = 1
            sel_gids.extend(gids[:n_sel])
            cal_gids.extend(gids[n_sel : n_sel + n_cal])
            dev_gids.extend(gids[n_sel + n_cal :])

    # Fallback if total val groups < 3 across all environments
    all_gids = sorted(by_group.keys())
    if not cal_gids and len(all_gids) >= 2:
        cal_gids = [sel_gids.pop()]
    if not dev_gids:
        if len(cal_gids) >= 2:
            dev_gids = [cal_gids.pop()]
        elif len(sel_gids) >= 2:
            dev_gids = [sel_gids.pop()]
        else:
            # Tiny smoke manifest with <3 total val groups
            dev_gids = list(cal_gids or sel_gids)
            cal_gids = list(cal_gids or sel_gids)

    def gather(gids: Iterable[int]) -> List[Dict[str, object]]:
        out = [ep for g in gids for ep in by_group[g]]
        return sorted(out, key=lambda e: int(e["episode_id"]))

    parts = {
        "val_select": gather(sel_gids),
        "val_cal": gather(cal_gids),
        "val_dev": gather(dev_gids),
    }

    if len(all_gids) >= 3:
        s_sel = {int(e["group_id"]) for e in parts["val_select"]}
        s_cal = {int(e["group_id"]) for e in parts["val_cal"]}
        s_dev = {int(e["group_id"]) for e in parts["val_dev"]}
        assert not (s_sel & s_cal) and not (s_sel & s_dev) and not (s_cal & s_dev), (
            "Group leakage detected inside val partition!"
        )
    return parts


def parse_planes_from_metadata(meta: Dict[str, object]) -> PlaneTuple:
    """Parse static reflector plane geometry from HDF5 attrs['metadata']['planes']."""
    planes = meta.get("planes")
    if not isinstance(planes, dict):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
        )

    o = np.asarray(planes["plane_p"], dtype=np.float64).reshape(-1, 3)
    n = np.asarray(planes["plane_n"], dtype=np.float64).reshape(-1, 3)
    u = np.asarray(planes["plane_u"], dtype=np.float64).reshape(-1, 3)
    v = np.asarray(planes["plane_v"], dtype=np.float64).reshape(-1, 3)
    e = np.asarray(planes["plane_extent"], dtype=np.float64).reshape(-1, 2)
    if not (len(o) == len(n) == len(u) == len(v) == len(e)):
        raise ValueError("Mismatched plane metadata array lengths")
    if not all(np.isfinite(arr).all() for arr in (o, n, u, v, e)):
        raise ValueError("Non-finite plane metadata values")
    return o, n, u, v, e


def load_episode(
    root: str | Path,
    entry: Dict[str, object],
    load_labels: bool = True,
    load_rd: bool = False,
) -> Tuple[EpisodeObs, EpisodeGT]:
    """Lazily read one complete episode from HDF5 shard(s) in strict read-only mode."""
    root_path = Path(root)
    pc_list: List[np.ndarray] = []
    pm_list: List[np.ndarray] = []
    bs_list: List[np.ndarray] = []
    ts_list: List[np.ndarray] = []
    tm_list: List[np.ndarray] = []
    lab_list: List[np.ndarray] = []
    dv_list: List[np.ndarray] = []
    rd_list: List[np.ndarray] = []
    meta: Dict[str, object] = {}

    for idx, shard in enumerate(entry["shards"]):
        h5_path = root_path / shard["path"]
        with h5py.File(h5_path, "r") as h:
            if idx == 0 and "metadata" in h.attrs:
                raw_meta = h.attrs["metadata"]
                if isinstance(raw_meta, bytes):
                    raw_meta = raw_meta.decode("utf-8")
                meta = json.loads(raw_meta)
            pc_list.append(np.asarray(h["point_cloud"][:], dtype=np.float32))
            pm_list.append(np.asarray(h["point_mask"][:], dtype=bool))
            bs_list.append(np.asarray(h["bs_positions"][:], dtype=np.float32))
            ts_list.append(np.asarray(h["truth_state"][:], dtype=np.float32))
            if "target_mask" in h:
                tm_list.append(np.asarray(h["target_mask"][:], dtype=bool))
            if load_labels and "labels" in h:
                lab_list.append(np.asarray(h["labels"][:], dtype=np.float32))
            if load_labels and "direct_visible" in h:
                dv_list.append(np.asarray(h["direct_visible"][:], dtype=bool))
            if load_rd and "rd_data" in h:
                # Always promote to FP32 immediately (guards against V11.3 FP16 overflow).
                rd_list.append(np.asarray(h["rd_data"][:], dtype=np.float32))

    point_cloud = np.concatenate(pc_list, axis=0) if len(pc_list) > 1 else pc_list[0]
    point_mask = np.concatenate(pm_list, axis=0) if len(pm_list) > 1 else pm_list[0]
    bs_positions = np.concatenate(bs_list, axis=0) if len(bs_list) > 1 else bs_list[0]
    truth_state = np.concatenate(ts_list, axis=0) if len(ts_list) > 1 else ts_list[0]

    if not np.isfinite(point_cloud).all():
        raise ValueError(f"Non-finite point_cloud in episode {entry['episode_id']}")
    if not np.isfinite(truth_state).all():
        raise ValueError(f"Non-finite truth_state in episode {entry['episode_id']}")
    if not np.isfinite(bs_positions).all():
        raise ValueError(f"Non-finite bs_positions in episode {entry['episode_id']}")

    # Station coordinates are static per episode; extract 2D [B, 3].
    bs = bs_positions[0].astype(np.float32, copy=False) if bs_positions.ndim == 3 else bs_positions.astype(np.float32, copy=False)
    if bs.ndim != 2 or bs.shape[1] != 3:
        raise ValueError(f"Expected bs shape [B, 3], got {bs.shape}")

    if tm_list:
        target_mask = np.concatenate(tm_list, axis=0) if len(tm_list) > 1 else tm_list[0]
    else:
        target_mask = np.ones(truth_state.shape[:2], dtype=bool)

    truth_frames = [
        truth_state[t, target_mask[t], :3].astype(np.float64, copy=False)
        for t in range(len(truth_state))
    ]

    labels = None
    if lab_list:
        labels = np.concatenate(lab_list, axis=0) if len(lab_list) > 1 else lab_list[0]

    direct_visible = None
    if dv_list:
        direct_visible = np.concatenate(dv_list, axis=0) if len(dv_list) > 1 else dv_list[0]

    if rd_list:
        rd_data = np.concatenate(rd_list, axis=0) if len(rd_list) > 1 else rd_list[0]
        if not np.isfinite(rd_data).all():
            raise ValueError(f"Non-finite rd_data in episode {entry['episode_id']}")
        meta = dict(meta, rd_data_shape=list(rd_data.shape))

    planes = parse_planes_from_metadata(meta)
    obs = EpisodeObs(
        episode_id=int(entry["episode_id"]),
        group_id=int(entry["group_id"]),
        split=str(entry["split"]),
        environment=str(entry.get("environment", meta.get("job", {}).get("environment", "unknown"))),
        bs_count=int(entry.get("bs", bs.shape[0])),
        target_count=int(entry.get("targets", truth_state.shape[1])),
        frames=int(point_cloud.shape[0]),
        point_cloud=point_cloud,
        point_mask=point_mask,
        bs=bs,
        planes=planes,
        metadata=meta,
    )
    gt = EpisodeGT(
        episode_id=int(entry["episode_id"]),
        truth_frames=truth_frames,
        labels=labels,
        direct_visible=direct_visible,
    )
    return obs, gt
