"""Streaming multi-target tracking evaluation, ghost/clutter FP attribution,
track continuity diagnostics, equal-recall PR curves, and sequence-level Bootstrap CIs.

Avoids O(N^2) list concatenation so 33,000 x 200-frame datasets evaluate cleanly in O(N) time.
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[2]
V1153_DIR = REPO_ROOT / "experiments" / "v1153"
if str(V1153_DIR) not in sys.path:
    sys.path.insert(0, str(V1153_DIR))

from radar_eval import xyz  # noqa: E402


def match_frame(
    truth: np.ndarray,
    pred: np.ndarray,
    c: float = 5.0,
    tau: float = 2.0,
) -> Tuple[float, float, float, int, int, int, float, Dict[int, int]]:
    """Compute GOSPA (p=2, alpha=2, cutoff c) and 1-to-1 matching (threshold tau).

    Returns:
        (loc2, miss2, false2, TP, FN, FP, sq_err_sum, pred_to_truth_map)
    """
    a, b = xyz(truth), xyz(pred)
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 0.0, 0.0, 0.0, 0, 0, 0, 0.0, {}
    if n == 0:
        return 0.0, 0.0, m * c * c / 2.0, 0, 0, m, 0.0, {}
    if m == 0:
        return 0.0, n * c * c / 2.0, 0.0, 0, n, 0, 0.0, {}

    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    gi, gj = linear_sum_assignment(np.minimum(d, c) ** 2)
    good = d[gi, gj] < c
    loc2 = float((d[gi[good], gj[good]] ** 2).sum())
    miss2 = float((n - int(good.sum())) * c * c / 2.0)
    false2 = float((m - int(good.sum())) * c * c / 2.0)

    ti, tj = linear_sum_assignment(np.where(d <= tau, d / tau, min(n, m) + 1.0))
    pred_to_truth: Dict[int, int] = {}
    sq_err = 0.0
    for i, j in zip(ti, tj):
        if d[i, j] <= tau:
            pred_to_truth[int(j)] = int(i)
            sq_err += float(d[i, j] ** 2)

    tp = len(pred_to_truth)
    fn = n - tp
    fp = m - tp
    return loc2, miss2, false2, tp, fn, fp, sq_err, pred_to_truth


def attribute_false_positives(
    pred: np.ndarray,
    matched_pred_indices: set[int],
    point_cloud_t: Optional[np.ndarray],
    point_mask_t: Optional[np.ndarray],
    labels_t: Optional[np.ndarray],
    assoc_radius: float = 3.5,
    fallback_radius: float = 6.0,
) -> Tuple[int, int, int, int]:
    """Attribute unmatched false-positive tracks to multipath ghost vs. random clutter.

    Uses HDF5 `labels[..., 0]` (1=direct, 2=ghost, 3=clutter) ONLY during evaluation.
    Returns (fp_ghost, fp_clutter, fp_dup_direct, fp_other).
    """
    b = xyz(pred)
    unmatched = [j for j in range(len(b)) if j not in matched_pred_indices]
    if not unmatched:
        return 0, 0, 0, 0
    if point_cloud_t is None or point_mask_t is None or labels_t is None:
        return 0, 0, 0, len(unmatched)

    valid_pts = point_cloud_t[point_mask_t]
    valid_cls = np.rint(labels_t[point_mask_t, 0]).astype(int)
    if len(valid_pts) == 0:
        return 0, 0, 0, len(unmatched)

    pts_xyz = valid_pts[:, :3].astype(np.float64, copy=False)
    fp_ghost = fp_clutter = fp_dup_direct = fp_other = 0
    for j in unmatched:
        dists = np.linalg.norm(pts_xyz - b[j], axis=-1)
        near = dists <= assoc_radius
        if not np.any(near):
            k_min = int(np.argmin(dists))
            if dists[k_min] <= fallback_radius:
                cls_id = int(valid_cls[k_min])
            else:
                fp_other += 1
                continue
        else:
            near_cls = valid_cls[near]
            # Majority vote among nearby detections; tie-break prioritizes ghost > clutter > direct.
            c2 = int(np.sum(near_cls == 2))
            c3 = int(np.sum(near_cls == 3))
            c1 = int(np.sum(near_cls == 1))
            if c2 == 0 and c3 == 0 and c1 == 0:
                fp_other += 1
                continue
            if c2 >= c3 and c2 >= c1:
                cls_id = 2
            elif c3 >= c1:
                cls_id = 3
            else:
                cls_id = 1

        if cls_id == 2:
            fp_ghost += 1
        elif cls_id == 3:
            fp_clutter += 1
        elif cls_id == 1:
            fp_dup_direct += 1
        else:
            fp_other += 1
    return fp_ghost, fp_clutter, fp_dup_direct, fp_other


class RunningTotals:
    """Constant-memory accumulator for per-frame, per-env, or overall tracking metrics."""

    __slots__ = (
        "frames",
        "loc2",
        "miss2",
        "false2",
        "tp",
        "fn",
        "fp",
        "sq_err",
        "fp_ghost",
        "fp_clutter",
        "fp_dup_direct",
        "fp_other",
        "ekf_active_sum",
    )

    def __init__(self) -> None:
        self.frames = 0
        self.loc2 = 0.0
        self.miss2 = 0.0
        self.false2 = 0.0
        self.tp = 0
        self.fn = 0
        self.fp = 0
        self.sq_err = 0.0
        self.fp_ghost = 0
        self.fp_clutter = 0
        self.fp_dup_direct = 0
        self.fp_other = 0
        self.ekf_active_sum = 0.0

    def add(
        self,
        loc2: float,
        miss2: float,
        false2: float,
        tp: int,
        fn: int,
        fp: int,
        sq_err: float,
        fp_ghost: int = 0,
        fp_clutter: int = 0,
        fp_dup_direct: int = 0,
        fp_other: int = 0,
        ekf_active: float = 0.0,
    ) -> None:
        self.frames += 1
        self.loc2 += loc2
        self.miss2 += miss2
        self.false2 += false2
        self.tp += tp
        self.fn += fn
        self.fp += fp
        self.sq_err += sq_err
        self.fp_ghost += fp_ghost
        self.fp_clutter += fp_clutter
        self.fp_dup_direct += fp_dup_direct
        self.fp_other += fp_other
        self.ekf_active_sum += ekf_active

    def summary(self, c: float = 5.0, tau: float = 2.0) -> Dict[str, object]:
        k = self.frames
        if k == 0:
            raise ValueError("Empty RunningTotals")
        tp, fn, fp = self.tp, self.fn, self.fp
        denom_f1 = 2 * tp + fn + fp
        denom_rec = tp + fn
        denom_prec = tp + fp
        return {
            "frames": k,
            "c": c,
            "tau": tau,
            "rms_gospa": float(((self.loc2 + self.miss2 + self.false2) / k) ** 0.5),
            "loc2": float(self.loc2 / k),
            "miss2": float(self.miss2 / k),
            "false2": float(self.false2 / k),
            "TP": tp,
            "FN": fn,
            "FP": fp,
            "FP_ghost": self.fp_ghost,
            "FP_clutter": self.fp_clutter,
            "FP_dup_direct": self.fp_dup_direct,
            "FP_other": self.fp_other,
            "RMSE": float((self.sq_err / tp) ** 0.5) if tp > 0 else "",
            "F1": float(2 * tp / denom_f1) if denom_f1 > 0 else "",
            "recall": float(tp / denom_rec) if denom_rec > 0 else "",
            "precision": float(tp / denom_prec) if denom_prec > 0 else "",
            "ghost_accept_rate": float(self.fp_ghost / denom_prec) if denom_prec > 0 else 0.0,
            "ghost_fp_share": float(self.fp_ghost / fp) if fp > 0 else 0.0,
            "fp_per_frame": float(fp / k),
            "fp_ghost_per_frame": float(self.fp_ghost / k),
            "fp_clutter_per_frame": float(self.fp_clutter / k),
            "fn_per_frame": float(fn / k),
            "ekf_duty": float(self.ekf_active_sum / k),
        }


def evaluate_episode_continuity(
    pred_seq: Sequence[Dict[str, object]],
    truth_frames: Sequence[np.ndarray],
    matches_per_frame: Sequence[Dict[int, int]],
    dt: float = 0.05,
) -> Dict[str, object]:
    """Compute IDSW, jerk, track breaks, cross-gap re-ID switches, max miss streak,
    first detection frame, and recovery latency for one episode.
    """
    adj_hist: Dict[int, Tuple[int, List[np.ndarray]]] = {}
    last_seen: Dict[int, Tuple[int, int]] = {}  # target_idx -> (last_frame, last_track_id)
    first_detect: Dict[int, int] = {}
    curr_miss_streak: Dict[int, int] = collections.defaultdict(int)
    max_miss_streak: Dict[int, int] = collections.defaultdict(int)

    idsw = 0
    opp = 0
    track_breaks = 0
    reid_switches = 0
    recovery_gaps: List[int] = []
    jerks: List[float] = []

    for t, (row, truth_t, pred_to_truth) in enumerate(zip(pred_seq, truth_frames, matches_per_frame)):
        n_targets = len(truth_t)
        truth_to_pred = {gt_i: pred_j for pred_j, gt_i in pred_to_truth.items()}
        ids = row["ids"]
        preds = xyz(row["pred"])
        next_adj: Dict[int, Tuple[int, List[np.ndarray]]] = {}

        for gt_i in range(n_targets):
            if gt_i in truth_to_pred:
                pred_j = truth_to_pred[gt_i]
                tid = int(ids[pred_j])
                if gt_i not in first_detect:
                    first_detect[gt_i] = t
                curr_miss_streak[gt_i] = 0

                # Adjacent frame IDSW & jerk
                prev = adj_hist.get(gt_i)
                if prev is not None:
                    opp += 1
                    if prev[0] != tid:
                        idsw += 1
                    vals = (prev[1] if prev[0] == tid else []) + [preds[pred_j]]
                else:
                    vals = [preds[pred_j]]
                vals = vals[-4:]
                if len(vals) == 4:
                    j_val = float(np.linalg.norm(np.diff(np.asarray(vals), n=3, axis=0)) / (dt**3))
                    jerks.append(j_val)
                next_adj[gt_i] = (tid, vals)

                # Cross-gap break & re-ID switch
                if gt_i in last_seen:
                    prev_t, prev_tid = last_seen[gt_i]
                    gap = t - prev_t - 1
                    if gap >= 1:
                        track_breaks += 1
                        recovery_gaps.append(gap)
                        if prev_tid != tid:
                            reid_switches += 1
                last_seen[gt_i] = (t, tid)
            else:
                curr_miss_streak[gt_i] += 1
                if curr_miss_streak[gt_i] > max_miss_streak[gt_i]:
                    max_miss_streak[gt_i] = curr_miss_streak[gt_i]

        adj_hist = next_adj

    return {
        "IDSW": idsw,
        "opp": opp,
        "track_breaks": track_breaks,
        "reid_switches": reid_switches,
        "max_miss_streak": int(max(max_miss_streak.values())) if max_miss_streak else 0,
        "recovery_events": len(recovery_gaps),
        "recovery_gap_sum": int(sum(recovery_gaps)),
        "first_detect_frames": list(first_detect.values()),
        "jerk_ep_med": float(np.median(jerks)) if jerks else np.nan,
    }


class MethodEvaluator:
    """Streaming evaluator for one baseline across an entire split (e.g., test or ood)."""

    def __init__(self, split_name: str, method: str, c: float = 5.0, tau: float = 2.0) -> None:
        self.split_name = split_name
        self.method = method
        self.c = c
        self.tau = tau

        self.overall = RunningTotals()
        self.by_frame: Dict[int, RunningTotals] = collections.defaultdict(RunningTotals)
        self.by_env: Dict[str, RunningTotals] = collections.defaultdict(RunningTotals)
        self.by_env_frame: Dict[Tuple[str, int], RunningTotals] = collections.defaultdict(RunningTotals)
        self.by_stratum: Dict[Tuple[str, int, int], RunningTotals] = collections.defaultdict(RunningTotals)

        self.episodes_count = 0
        self.idsw = 0
        self.opp = 0
        self.track_breaks = 0
        self.reid_switches = 0
        self.max_miss_streak = 0
        self.recovery_events = 0
        self.recovery_gap_sum = 0
        self.first_detect_all: List[int] = []
        self.jerk_ep_meds: List[float] = []

        # Per-episode compact summary for sequence-level bootstrap CIs
        self.episode_rows: List[Dict[str, object]] = []
        self.episode_bootstrap_stats: Dict[int, np.ndarray] = {}

    def add_episode(
        self,
        obs,
        gt,
        pred_seq: Sequence[Dict[str, object]],
    ) -> List[Dict[int, int]]:
        """Evaluate one episode and update all streaming accumulators.

        Returns per-frame pred_to_truth dicts (used for paired common-target analysis).
        """
        if len(pred_seq) != len(gt.truth_frames):
            raise ValueError(
                f"Frame count mismatch for episode {obs.episode_id}: "
                f"pred={len(pred_seq)} vs gt={len(gt.truth_frames)}"
            )

        ep_tot = RunningTotals()
        matches_per_frame: List[Dict[int, int]] = []
        env = obs.environment
        stratum = (env, obs.bs_count, obs.target_count)

        for t, (row, truth_t) in enumerate(zip(pred_seq, gt.truth_frames)):
            if int(row["episode"]) != obs.episode_id or int(row["frame"]) != t:
                raise ValueError(f"Misaligned frame ({row['episode']}, {row['frame']}) vs ({obs.episode_id}, {t})")
            pred_t = xyz(row["pred"])
            loc2, miss2, false2, tp, fn, fp, sq_err, p2t = match_frame(
                truth_t, pred_t, c=self.c, tau=self.tau
            )
            matches_per_frame.append(p2t)

            lab_t = gt.labels[t] if gt.labels is not None else None
            fp_g, fp_c, fp_d, fp_o = attribute_false_positives(
                pred_t,
                set(p2t.keys()),
                obs.point_cloud[t],
                obs.point_mask[t],
                lab_t,
            )
            ekf_act = float(row.get("ekf_active", 0.0))

            for acc in (
                self.overall,
                self.by_frame[t],
                self.by_env[env],
                self.by_env_frame[(env, t)],
                self.by_stratum[stratum],
                ep_tot,
            ):
                acc.add(loc2, miss2, false2, tp, fn, fp, sq_err, fp_g, fp_c, fp_d, fp_o, ekf_act)

        cont = evaluate_episode_continuity(pred_seq, gt.truth_frames, matches_per_frame)
        self.episodes_count += 1
        self.idsw += int(cont["IDSW"])
        self.opp += int(cont["opp"])
        self.track_breaks += int(cont["track_breaks"])
        self.reid_switches += int(cont["reid_switches"])
        self.max_miss_streak = max(self.max_miss_streak, int(cont["max_miss_streak"]))
        self.recovery_events += int(cont["recovery_events"])
        self.recovery_gap_sum += int(cont["recovery_gap_sum"])
        self.first_detect_all.extend(cont["first_detect_frames"])
        if np.isfinite(cont["jerk_ep_med"]):
            self.jerk_ep_meds.append(float(cont["jerk_ep_med"]))

        ep_sum = ep_tot.summary(c=self.c, tau=self.tau)
        self.episode_rows.append(
            {
                "split": self.split_name,
                "method": self.method,
                "episode_id": obs.episode_id,
                "environment": env,
                "bs": obs.bs_count,
                "targets": obs.target_count,
                **ep_sum,
                "IDSW": cont["IDSW"],
                "opp": cont["opp"],
                "track_breaks": cont["track_breaks"],
                "reid_switches": cont["reid_switches"],
                "max_miss_streak": cont["max_miss_streak"],
                "jerk_med": cont["jerk_ep_med"] if np.isfinite(cont["jerk_ep_med"]) else "",
            }
        )
        # Compact vector for exact sequence-level bootstrap: [TP, FP, FN, FP_ghost, gospa2_sum, frames]
        self.episode_bootstrap_stats[obs.episode_id] = np.array(
            [
                ep_tot.tp,
                ep_tot.fp,
                ep_tot.fn,
                ep_tot.fp_ghost,
                ep_tot.loc2 + ep_tot.miss2 + ep_tot.false2,
                ep_tot.frames,
            ],
            dtype=np.float64,
        )
        return matches_per_frame

    def overall_row(self) -> Dict[str, object]:
        s = self.overall.summary(c=self.c, tau=self.tau)
        return {
            "split": self.split_name,
            "method": self.method,
            "episodes": self.episodes_count,
            **s,
            "IDSW": self.idsw,
            "opp": self.opp,
            "track_breaks": self.track_breaks,
            "reid_switches": self.reid_switches,
            "max_miss_streak": self.max_miss_streak,
            "mean_recovery_frames": (
                float(self.recovery_gap_sum / self.recovery_events)
                if self.recovery_events > 0
                else 0.0
            ),
            "mean_first_detect_frame": (
                float(np.mean(self.first_detect_all)) if self.first_detect_all else ""
            ),
            "jerk_med": float(np.median(self.jerk_ep_meds)) if self.jerk_ep_meds else "",
        }

    def frame_rows(self) -> List[Dict[str, object]]:
        rows = []
        for t in sorted(self.by_frame.keys()):
            rows.append(
                {
                    "split": self.split_name,
                    "method": self.method,
                    "t": t,
                    **self.by_frame[t].summary(c=self.c, tau=self.tau),
                }
            )
        return rows

    def env_rows(self) -> List[Dict[str, object]]:
        rows = []
        for env in sorted(self.by_env.keys()):
            rows.append(
                {
                    "split": self.split_name,
                    "method": self.method,
                    "environment": env,
                    **self.by_env[env].summary(c=self.c, tau=self.tau),
                }
            )
        return rows

    def env_frame_rows(self) -> List[Dict[str, object]]:
        rows = []
        for env, t in sorted(self.by_env_frame.keys()):
            rows.append(
                {
                    "split": self.split_name,
                    "method": self.method,
                    "environment": env,
                    "t": t,
                    **self.by_env_frame[(env, t)].summary(c=self.c, tau=self.tau),
                }
            )
        return rows

    def stratum_rows(self) -> List[Dict[str, object]]:
        rows = []
        for env, bs_n, tgt_n in sorted(self.by_stratum.keys()):
            rows.append(
                {
                    "split": self.split_name,
                    "method": self.method,
                    "environment": env,
                    "bs": bs_n,
                    "targets": tgt_n,
                    **self.by_stratum[(env, bs_n, tgt_n)].summary(c=self.c, tau=self.tau),
                }
            )
        return rows


class PairedCommonAccumulator:
    """Streaming common-target RMSE difference tracker between (ref_method, target_method)."""

    def __init__(self, split_name: str, ref_method: str, target_method: str) -> None:
        self.split_name = split_name
        self.ref_method = ref_method
        self.target_method = target_method
        self.ep_stats: List[Tuple[float, float, int, int]] = []

    def add_episode(
        self,
        truth_frames: Sequence[np.ndarray],
        ref_seq: Sequence[Dict[str, object]],
        ref_matches: Sequence[Dict[int, int]],
        tgt_seq: Sequence[Dict[str, object]],
        tgt_matches: Sequence[Dict[int, int]],
    ) -> None:
        ea = eb = 0.0
        n = changed = 0
        for truth_t, ra, ma, rb, mb in zip(truth_frames, ref_seq, ref_matches, tgt_seq, tgt_matches):
            t2a = {gt_i: pj for pj, gt_i in ma.items()}
            t2b = {gt_i: pj for pj, gt_i in mb.items()}
            pa = xyz(ra["pred"])
            pb = xyz(rb["pred"])
            for gt_i in t2a.keys() & t2b.keys():
                y = truth_t[gt_i]
                p = pa[t2a[gt_i]]
                q = pb[t2b[gt_i]]
                ea += float(np.sum((p - y) ** 2))
                eb += float(np.sum((q - y) ** 2))
                if float(np.linalg.norm(p - q)) > 1e-6:
                    changed += 1
                n += 1
        self.ep_stats.append((ea, eb, n, changed))

    def summarize(self, n_boot: int = 5000, seed: int = 54) -> Dict[str, object]:
        s = np.asarray(self.ep_stats, dtype=np.float64)
        total = s.sum(axis=0)
        common = int(total[2])
        changed = int(total[3])
        if common == 0:
            return {
                "split": self.split_name,
                "method": self.target_method,
                "ref": self.ref_method,
                "common": 0,
                "changed": 0,
                "delta_m": "",
                "lo": "",
                "hi": "",
            }
        delta_all = float(np.sqrt(total[1] / common) - np.sqrt(total[0] / common))
        rng = np.random.default_rng(seed)
        idx = rng.integers(len(s), size=(n_boot, len(s)))
        boot = s[idx].sum(axis=1)
        valid = boot[:, 2] > 0
        if not np.any(valid):
            lo = hi = delta_all
        else:
            b = boot[valid]
            deltas = np.sqrt(b[:, 1] / b[:, 2]) - np.sqrt(b[:, 0] / b[:, 2])
            lo, hi = [float(x) for x in np.percentile(deltas, [2.5, 97.5])]
        return {
            "split": self.split_name,
            "method": self.target_method,
            "ref": self.ref_method,
            "common": common,
            "changed": changed,
            "delta_m": delta_all,
            "lo": lo,
            "hi": hi,
        }


def bootstrap_metric_intervals(
    split_name: str,
    ref_eval: MethodEvaluator,
    tgt_eval: MethodEvaluator,
    n_boot: int = 5000,
    seed: int = 54,
) -> List[Dict[str, object]]:
    """Sequence-level paired Bootstrap 95% CIs for (tgt - ref) on F1, recall, precision,
    RMS GOSPA, and ghost_accept_rate.
    """
    ep_ids = sorted(set(ref_eval.episode_bootstrap_stats) & set(tgt_eval.episode_bootstrap_stats))
    if not ep_ids:
        return []
    a = np.stack([ref_eval.episode_bootstrap_stats[e] for e in ep_ids], axis=0)
    b = np.stack([tgt_eval.episode_bootstrap_stats[e] for e in ep_ids], axis=0)

    def agg(arr: np.ndarray) -> np.ndarray:
        tp, fp, fn, fp_g, g2, fr = arr.T
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(1.0, 2 * tp + fp + fn), np.nan)
        rec = np.where(tp + fn > 0, tp / np.maximum(1.0, tp + fn), np.nan)
        prec = np.where(tp + fp > 0, tp / np.maximum(1.0, tp + fp), np.nan)
        gospa = np.sqrt(g2 / np.maximum(1.0, fr))
        gar = np.where(tp + fp > 0, fp_g / np.maximum(1.0, tp + fp), 0.0)
        return np.stack([f1, rec, prec, gospa, gar], axis=1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ep_ids), size=(n_boot, len(ep_ids)))
    diff = agg(b[idx].sum(axis=1)) - agg(a[idx].sum(axis=1))
    point_diff = (agg(b.sum(axis=0, keepdims=True)) - agg(a.sum(axis=0, keepdims=True)))[0]

    names = ["F1", "recall", "precision", "rms_gospa", "ghost_accept_rate"]
    rows = []
    for k, name in enumerate(names):
        col = diff[:, k]
        col = col[np.isfinite(col)]
        if len(col) == 0:
            lo = hi = ""
        else:
            lo, hi = [float(x) for x in np.percentile(col, [2.5, 97.5])]
        rows.append(
            {
                "split": split_name,
                "method": tgt_eval.method,
                "ref": ref_eval.method,
                "metric": name,
                "delta": float(point_diff[k]) if np.isfinite(point_diff[k]) else "",
                "lo": lo,
                "hi": hi,
            }
        )
    return rows
