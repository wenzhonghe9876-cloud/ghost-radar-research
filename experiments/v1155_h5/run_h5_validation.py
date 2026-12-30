"""End-to-end interface-aligned validation of all V11.5.4 baselines on the V11.3.1 HDF5 dataset.

Supports:
  - E1 read-only dataset audit (--audit-only)
  - Parallel CPU worker pools for feature extraction & frozen evaluation (--workers N)
  - Resumable evaluation from frozen checkpoints (--ckpt-dir)
  - E2 equal-information rule baseline (B7_MapRule) + B1-B7 + Mean + Gate53 + Gate54
  - E3 5 independently retrained ablations (NoEKF, NoMap, HeightOnly, BlockOnly, MirrorOnly)
  - Counterfactual stress tests (EKFOff, MapOff, MapShift, Always) & live batch=1 latency
  - Automatic multi-baseline, multi-metric frame-by-frame line plotting (--plot)
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from multiprocessing import Pool
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from baselines_h5 import (  # noqa: E402
    B1_STD,
    B2_STD,
    GATE54_MODES,
    apply_gate54_frame,
    collect_gate54_samples,
    extract_b7_frontend_episode,
    extract_gate54_packs_episode,
    fit_gate54_net,
    load_models_from_dir,
    measure_live_latency,
    run_b7_from_frontend,
    run_b7_map_rule_episode,
    run_ekf_episode,
    run_gate53_episode,
    run_residual_episode,
    train_b7_mix,
    train_gate53,
    train_residual_models,
)
from h5_adapter import (  # noqa: E402
    bind_manifest,
    load_episode,
    partition_val_episodes,
    select_stratified_episodes,
)
from metrics_h5 import (  # noqa: E402
    MethodEvaluator,
    PairedCommonAccumulator,
    RunningTotals,
    attribute_false_positives,
    bootstrap_metric_intervals,
    match_frame,
)


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(SCRIPT_DIR.parents[1]),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# E1 Read-Only Dataset Audit
# ---------------------------------------------------------------------------


def run_dataset_audit(
    man: Dict[str, object],
    val_parts: Dict[str, List[Dict[str, object]]],
    out_dir: Path,
    sample_limit: int = 200,
    seed: int = 54,
) -> None:
    """Perform E1 read-only integrity audit on manifest & HDF5 shards without writing to RADAR_DATA."""
    root = Path(man["root"])
    episodes = man["episodes"]
    split_counts = collections.Counter(str(e["split"]) for e in episodes)
    stratum_counts = collections.Counter(
        (str(e["split"]), str(e.get("environment", "unknown")), int(e.get("bs", 0)), int(e.get("targets", 0)))
        for e in episodes
    )
    frame_lengths = sorted({int(e["frames"]) for e in episodes})

    # Verify zero group_id overlap across all 6 effective roles
    role_groups = {
        "train": {int(e["group_id"]) for e in episodes if e["split"] == "train"},
        "val_select": {int(e["group_id"]) for e in val_parts["val_select"]},
        "val_cal": {int(e["group_id"]) for e in val_parts["val_cal"]},
        "val_dev": {int(e["group_id"]) for e in val_parts["val_dev"]},
        "test": {int(e["group_id"]) for e in episodes if e["split"] == "test"},
        "ood": {int(e["group_id"]) for e in episodes if e["split"] == "ood"},
    }
    overlaps = {}
    role_names = list(role_groups.keys())
    for i in range(len(role_names)):
        for j in range(i + 1, len(role_names)):
            inter = role_groups[role_names[i]] & role_groups[role_names[j]]
            if inter:
                overlaps[f"{role_names[i]}_vs_{role_names[j]}"] = len(inter)

    check_eps = select_stratified_episodes(episodes, max_episodes=sample_limit, seed=seed)
    rd_dtypes = collections.Counter()
    class_totals = collections.Counter()
    plane_counts = collections.Counter()
    pc_dims = set()
    nonfinite_eps = []
    missing_planes = 0

    for entry in check_eps:
        try:
            obs, gt = load_episode(root, entry, load_labels=True, load_rd=True)
            pc_dims.add(int(obs.point_cloud.shape[-1]))
            plane_counts[len(obs.planes[0])] += 1
            if len(obs.planes[0]) == 0:
                missing_planes += 1
            h5_path = root / entry["shards"][0]["path"]
            with h5py.File(h5_path, "r") as h:
                if "rd_data" in h:
                    rd_dtypes[str(h["rd_data"].dtype)] += 1
            if gt.labels is not None:
                valid_cls = np.rint(gt.labels[obs.point_mask, 0]).astype(int)
                for cid in (1, 2, 3):
                    class_totals[cid] += int(np.sum(valid_cls == cid))
        except Exception as exc:
            nonfinite_eps.append({"episode_id": entry["episode_id"], "error": repr(exc)})

    audit = {
        "data_root": str(root),
        "schema_version": man.get("schema_version"),
        "config_hash": man.get("config_hash"),
        "complete_manifest": bool(man.get("complete", False)),
        "total_episodes": len(episodes),
        "split_counts": dict(split_counts),
        "val_subsplit_counts": {k: len(v) for k, v in val_parts.items()},
        "frame_lengths": frame_lengths,
        "group_overlaps": overlaps,
        "audited_episodes": len(check_eps),
        "point_cloud_dims": sorted(pc_dims),
        "rd_dtypes_sampled": dict(rd_dtypes),
        "plane_counts_sampled": {str(k): v for k, v in sorted(plane_counts.items())},
        "missing_planes_count": missing_planes,
        "detected_class_totals_sampled": {
            "direct_1": int(class_totals[1]),
            "ghost_2": int(class_totals[2]),
            "clutter_3": int(class_totals[3]),
        },
        "corrupted_episodes": nonfinite_eps,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    stratum_rows = [
        {"split": sp, "environment": env, "bs": bs_n, "targets": tgt_n, "episodes": cnt}
        for (sp, env, bs_n, tgt_n), cnt in sorted(stratum_counts.items())
    ]
    write_csv(out_dir / "dataset_audit_stratum.csv", stratum_rows)

    print("=== E1 DATASET AUDIT SUMMARY ===", flush=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
    if nonfinite_eps:
        raise RuntimeError(f"Audit detected {len(nonfinite_eps)} corrupted episodes! See dataset_audit.json.")


# ---------------------------------------------------------------------------
# Dev Tuning (Gate54 + E2 B7_MapRule)
# ---------------------------------------------------------------------------


def tune_gate54_and_map_rule(
    root: Path,
    cal_entries: Sequence[Dict[str, object]],
    dev_entries: Sequence[Dict[str, object]],
    mix_net: torch.nn.Module,
    alphas: Sequence[float],
    cuts: Sequence[float],
    frontend: str,
    std_override: Optional[Tuple[float, float, float, float]],
    epochs: int,
    seed: int,
    device: str,
    workers: int,
    out_dir: Path,
) -> Tuple[float, float, float, torch.nn.Module, List[Dict[str, object]]]:
    """Train Gate54 on val_cal per alpha and choose (alpha, cut, mirror_rule_cut) strictly on val_dev."""
    b7_dev_eval = MethodEvaluator("val_dev", "B7")
    dev_cache = []
    for entry in dev_entries:
        obs, gt = load_episode(root, entry, load_labels=True)
        b7_front = extract_b7_frontend_episode(obs, frontend=frontend)
        b7_seq_ref = run_b7_from_frontend(b7_front, mix_net, alpha=0.65)
        b7_dev_eval.add_episode(obs, gt, b7_seq_ref)
        dev_cache.append((obs, gt, b7_front))
    b7_ref = b7_dev_eval.overall_row()

    def _float_or_inf(v) -> float:
        return float(v) if v != "" else float("inf")

    def _float_or_zero(v) -> float:
        return float(v) if v != "" else 0.0

    b7_rec = _float_or_zero(b7_ref["recall"])
    b7_rmse = _float_or_inf(b7_ref["RMSE"])

    # Tune Gate54 (alpha, cut)
    tune_rows: List[Dict[str, object]] = []
    trained_nets: Dict[float, torch.nn.Module] = {}

    for alpha in alphas:
        x_c, d_c, y_c, l_c = collect_gate54_samples(
            root,
            cal_entries,
            mix_net,
            alpha=alpha,
            mode_name="Gate54",
            frontend=frontend,
            std_override=std_override,
            seed=seed,
            workers=workers,
        )
        net = fit_gate54_net(x_c, d_c, y_c, l_c, epochs=epochs, seed=seed, device=device)
        trained_nets[alpha] = net
        torch.save(net.state_dict(), out_dir / "checkpoints" / f"gate54_alpha{alpha}.pt")

        dev_packs = []
        for obs, gt, b7_front in dev_cache:
            b7_seq = run_b7_from_frontend(b7_front, mix_net, alpha=alpha)
            packs = extract_gate54_packs_episode(obs, b7_seq, std_override=std_override)
            dev_packs.append((obs, gt, b7_seq, packs))

        for cut in cuts:
            ev = MethodEvaluator("val_dev", f"Gate54_a{alpha}_c{cut}")
            for obs, gt, b7_seq, packs in dev_packs:
                out_seq = [apply_gate54_frame(r, p, net, cut) for r, p in zip(b7_seq, packs)]
                ev.add_episode(obs, gt, out_seq)
            row = ev.overall_row()
            tune_rows.append(
                {
                    "alpha": alpha,
                    "cut": cut,
                    "RMSE": row["RMSE"],
                    "F1": row["F1"],
                    "recall": row["recall"],
                    "precision": row["precision"],
                    "rms_gospa": row["rms_gospa"],
                    "FP": row["FP"],
                    "FP_ghost": row["FP_ghost"],
                    "FN": row["FN"],
                    "jerk_med": row["jerk_med"],
                }
            )

    feasible = [
        r
        for r in tune_rows
        if _float_or_zero(r["recall"]) >= b7_rec - 0.02 and _float_or_inf(r["RMSE"]) <= b7_rmse
    ]
    if not feasible:
        feasible = [r for r in tune_rows if _float_or_zero(r["recall"]) >= b7_rec - 0.02] or tune_rows
    best = min(feasible, key=lambda r: float(r["rms_gospa"]))
    best_alpha = float(best["alpha"])
    best_cut = float(best["cut"])

    # Tune E2 equal-information B7_MapRule mirror threshold on val_dev under the same recall guard
    rule_grid = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.01]
    rule_rows: List[Dict[str, object]] = []
    for m_cut in rule_grid:
        ev = MethodEvaluator("val_dev", f"B7_MapRule_{m_cut}")
        for obs, gt, b7_front in dev_cache:
            b7_seq = run_b7_from_frontend(b7_front, mix_net, alpha=best_alpha)
            rule_seq = run_b7_map_rule_episode(obs, b7_seq, mirror_cut=m_cut)
            ev.add_episode(obs, gt, rule_seq)
        rr = ev.overall_row()
        rule_rows.append(
            {
                "mirror_cut": m_cut,
                "RMSE": rr["RMSE"],
                "F1": rr["F1"],
                "recall": rr["recall"],
                "precision": rr["precision"],
                "rms_gospa": rr["rms_gospa"],
                "FP": rr["FP"],
                "FP_ghost": rr["FP_ghost"],
                "FN": rr["FN"],
            }
        )
    feas_rule = [r for r in rule_rows if _float_or_zero(r["recall"]) >= b7_rec - 0.02] or rule_rows
    best_rule = min(feas_rule, key=lambda r: float(r["rms_gospa"]))
    best_mirror_cut = float(best_rule["mirror_cut"])

    choice = {
        "alpha": best_alpha,
        "cut": best_cut,
        "mirror_rule_cut": best_mirror_cut,
        "b7_dev_ref": {k: b7_ref[k] for k in ("RMSE", "F1", "recall", "precision", "rms_gospa", "FP", "FN")},
        "selected_dev": best,
        "selected_map_rule_dev": best_rule,
    }
    (out_dir / "choice_h5.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    write_csv(out_dir / "tune_dev.csv", tune_rows)
    write_csv(out_dir / "tune_map_rule_dev.csv", rule_rows)
    return best_alpha, best_cut, best_mirror_cut, trained_nets[best_alpha], tune_rows


# ---------------------------------------------------------------------------
# Parallel Episode Inference Worker for Frozen Evaluation
# ---------------------------------------------------------------------------

_EVAL_CTX: Dict[str, object] = {}


def _init_eval_worker(ctx: Dict[str, object]) -> None:
    torch.set_num_threads(1)
    models, _ = load_models_from_dir(
        Path(ctx["ckpt_dir"]),
        alpha=float(ctx["alpha"]),
        load_retrained=bool(ctx["retrain_modes"]),
    )
    _EVAL_CTX.clear()
    _EVAL_CTX.update(ctx)
    _EVAL_CTX["models"] = models


def _infer_episode_from_ctx(
    entry: Dict[str, object],
    ctx: Dict[str, object],
) -> Tuple[Dict[str, object], Dict[str, List[Dict[str, object]]], Dict[str, List[Dict[str, object]]]]:
    root = Path(ctx["root"])
    models: Dict[str, object] = ctx["models"]
    alpha = float(ctx["alpha"])
    cut = float(ctx["cut"])
    mirror_rule_cut = float(ctx["mirror_rule_cut"])
    frontend = str(ctx["frontend"])
    std_override = ctx["std_override"]
    retrain_modes: Sequence[str] = ctx["retrain_modes"]
    run_stress = bool(ctx["run_stress"])

    obs, _ = load_episode(root, entry, load_labels=False)
    mix_net: torch.nn.Module = models["B7_mix"]
    gate53_net: torch.nn.Module = models["Gate53"]
    gate54_net: torch.nn.Module = models["Gate54"]

    preds: Dict[str, List[Dict[str, object]]] = {}
    preds["B1"] = run_ekf_episode(obs, std_override=std_override)
    preds["B2"] = run_ekf_episode(obs, std_override=B2_STD if std_override is not None else None)
    for name in ("B3", "B4", "B5", "B6"):
        preds[name] = run_residual_episode(preds["B1"], name, models[name])

    b7_front = extract_b7_frontend_episode(obs, frontend=frontend)
    # Keep frozen B7 / Mean / Gate53 strictly at V11.5.4 reference Continuity(0.65)
    preds["B7"] = run_b7_from_frontend(b7_front, mix_net, alpha=0.65)
    b7_for_gate = preds["B7"] if abs(alpha - 0.65) < 1e-9 else run_b7_from_frontend(b7_front, mix_net, alpha=alpha)
    preds["B7_MapRule"] = run_b7_map_rule_episode(obs, b7_for_gate, mirror_cut=mirror_rule_cut)
    preds["Mean"] = run_gate53_episode(preds["B1"], preds["B7"], None)
    preds["Gate53"] = run_gate53_episode(preds["B1"], preds["B7"], gate53_net)

    packs_54 = extract_gate54_packs_episode(obs, b7_for_gate, std_override=std_override)
    preds["Gate54"] = [apply_gate54_frame(r, p, gate54_net, cut) for r, p in zip(b7_for_gate, packs_54)]

    for m_name in retrain_modes:
        spec = GATE54_MODES[m_name]
        packs_m = extract_gate54_packs_episode(
            obs,
            b7_for_gate,
            std_override=std_override,
            use_ekf=bool(spec["use_ekf"]),
            use_map_trigger=bool(spec["use_map_trigger"]),
            disable_map_feats=(m_name == "Gate54_NoMap_retrain"),
        )
        preds[m_name] = [
            apply_gate54_frame(
                r,
                p,
                models[m_name],
                cut,
                zero_cols=spec["zero_cols"],
                zero_ekf_delta=bool(spec["zero_ekf_delta"]),
            )
            for r, p in zip(b7_for_gate, packs_m)
        ]

    stress_preds: Dict[str, List[Dict[str, object]]] = {}
    if run_stress:
        stress_cfgs = {
            "EKFOff": dict(use_ekf=False, use_map_trigger=True, force_ekf=False, disable_map_feats=False, map_shift_m=0.0, zc=(2, 4), zed=True),
            "MapOff": dict(use_ekf=True, use_map_trigger=False, force_ekf=False, disable_map_feats=True, map_shift_m=0.0, zc=(5, 6, 7), zed=False),
            "MapShift": dict(use_ekf=True, use_map_trigger=True, force_ekf=False, disable_map_feats=False, map_shift_m=2.0, zc=(), zed=False),
            "Always": dict(use_ekf=True, use_map_trigger=True, force_ekf=True, disable_map_feats=False, map_shift_m=0.0, zc=(), zed=False),
        }
        for s_name, sc in stress_cfgs.items():
            s_packs = extract_gate54_packs_episode(
                obs,
                b7_for_gate,
                std_override=std_override,
                use_ekf=sc["use_ekf"],
                use_map_trigger=sc["use_map_trigger"],
                force_ekf=sc["force_ekf"],
                disable_map_feats=sc["disable_map_feats"],
                map_shift_m=sc["map_shift_m"],
            )
            stress_preds[s_name] = [
                apply_gate54_frame(r, p, gate54_net, cut, zero_cols=sc["zc"], zero_ekf_delta=sc["zed"])
                for r, p in zip(b7_for_gate, s_packs)
            ]
    return entry, preds, stress_preds


def _eval_worker(entry: Dict[str, object]):
    return _infer_episode_from_ctx(entry, _EVAL_CTX)


def evaluate_split(
    root: Path,
    split_name: str,
    entries: Sequence[Dict[str, object]],
    models: Dict[str, object],
    ckpt_dir: Path,
    alpha: float,
    cut: float,
    mirror_rule_cut: float,
    *,
    frontend: str = "front51",
    std_override: Optional[Tuple[float, float, float, float]] = B1_STD,
    retrain_modes: Sequence[str] = (),
    run_stress: bool = True,
    n_boot: int = 5000,
    seed: int = 54,
    workers: int = 1,
    out_dir: Path,
) -> Dict[str, object]:
    """Stream all episodes in a split through every aligned baseline (with optional multiprocessing)."""
    core_methods = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B7_MapRule", "Mean", "Gate53", "Gate54"]
    all_methods = list(core_methods) + list(retrain_modes)
    evaluators: Dict[str, MethodEvaluator] = {
        m: MethodEvaluator(split_name, m) for m in all_methods
    }

    paired_specs: List[Tuple[str, str]] = []
    for m in all_methods:
        if m != "B1":
            paired_specs.append(("B1", m))
    for m in ["B7_MapRule", "Gate53", "Gate54"] + list(retrain_modes):
        paired_specs.append(("B7", m))
    paired_specs.extend([("Gate53", "Gate54"), ("B7_MapRule", "Gate54")])
    paired_accs: Dict[Tuple[str, str], PairedCommonAccumulator] = {
        (ref, tgt): PairedCommonAccumulator(split_name, ref, tgt) for ref, tgt in paired_specs
    }

    stress_names = ["EKFOff", "MapOff", "MapShift", "Always"] if run_stress else []
    stress_evals: Dict[str, MethodEvaluator] = {
        s: MethodEvaluator(split_name, s) for s in stress_names
    }

    pr_thresholds = [round(x, 2) for x in np.linspace(0.0, 0.95, 20)]
    pr_methods = ["B7", "B7_MapRule", "Gate54"] + [
        m for m in ("Gate54_NoEKF_retrain", "Gate54_NoMap_retrain") if m in retrain_modes
    ]
    pr_totals: Dict[Tuple[str, float], RunningTotals] = {
        (m, th): RunningTotals() for m in pr_methods for th in pr_thresholds
    }

    ctx = {
        "root": str(root),
        "ckpt_dir": str(ckpt_dir),
        "alpha": alpha,
        "cut": cut,
        "mirror_rule_cut": mirror_rule_cut,
        "frontend": frontend,
        "std_override": std_override,
        "retrain_modes": list(retrain_modes),
        "run_stress": run_stress,
    }

    t_start = time.monotonic()

    def _consume(idx: int, entry: Dict[str, object], preds: Dict[str, List[Dict[str, object]]], stress_preds: Dict[str, List[Dict[str, object]]]) -> None:
        obs, gt = load_episode(root, entry, load_labels=True)
        ep_matches: Dict[str, List[Dict[int, int]]] = {}
        for m in all_methods:
            ep_matches[m] = evaluators[m].add_episode(obs, gt, preds[m])

        for (ref, tgt), acc in paired_accs.items():
            acc.add_episode(gt.truth_frames, preds[ref], ep_matches[ref], preds[tgt], ep_matches[tgt])

        for m in pr_methods:
            seq_m = preds[m]
            for t, (row_m, truth_t) in enumerate(zip(seq_m, gt.truth_frames)):
                all_p = np.asarray(row_m.get("all_pred", row_m["pred"]), dtype=np.float64).reshape(-1, 3)
                all_s = np.asarray(row_m.get("all_scores", row_m.get("score", [])), dtype=np.float64)
                lab_t = gt.labels[t] if gt.labels is not None else None
                for th in pr_thresholds:
                    if len(all_p) > 0 and len(all_s) == len(all_p):
                        sub_p = all_p[all_s >= th]
                    else:
                        sub_p = np.empty((0, 3), dtype=np.float64)
                    loc2, miss2, false2, tp, fn, fp, sq_err, p2t = match_frame(truth_t, sub_p)
                    fp_g, fp_c, fp_d, fp_o = attribute_false_positives(
                        sub_p, set(p2t.keys()), obs.point_cloud[t], obs.point_mask[t], lab_t
                    )
                    pr_totals[(m, th)].add(loc2, miss2, false2, tp, fn, fp, sq_err, fp_g, fp_c, fp_d, fp_o)

        if run_stress:
            for s_name in stress_names:
                stress_evals[s_name].add_episode(obs, gt, stress_preds[s_name])

        if idx == 1 or idx % 25 == 0 or idx == len(entries):
            elapsed = time.monotonic() - t_start
            rate = idx / max(1e-6, elapsed)
            eta_min = (len(entries) - idx) / max(1e-6, rate) / 60.0
            print(
                f"[{split_name}] {idx}/{len(entries)} episodes ({elapsed:.1f}s, {rate:.2f} ep/s, ETA {eta_min:.1f}m)",
                flush=True,
            )

    if workers > 1 and len(entries) > 1:
        with Pool(processes=min(workers, len(entries)), initializer=_init_eval_worker, initargs=(ctx,)) as pool:
            for idx, (entry, preds, stress_preds) in enumerate(pool.imap(_eval_worker, entries, chunksize=1), start=1):
                _consume(idx, entry, preds, stress_preds)
    else:
        local_ctx = dict(ctx, models=models)
        for idx, entry in enumerate(entries, start=1):
            e_out, preds, stress_preds = _infer_episode_from_ctx(entry, local_ctx)
            _consume(idx, e_out, preds, stress_preds)

    scores_rows = [evaluators[m].overall_row() for m in all_methods]
    frames_rows = [r for m in all_methods for r in evaluators[m].frame_rows()]
    env_rows = [r for m in all_methods for r in evaluators[m].env_rows()]
    env_frame_rows = [r for m in all_methods for r in evaluators[m].env_frame_rows()]
    stratum_rows = [r for m in all_methods for r in evaluators[m].stratum_rows()]
    episode_rows = [r for m in all_methods for r in evaluators[m].episode_rows]
    pair_rows = [acc.summarize(n_boot=n_boot, seed=seed) for acc in paired_accs.values()]

    interval_rows: List[Dict[str, object]] = []
    for m in ["B7_MapRule", "Gate54"] + list(retrain_modes):
        interval_rows.extend(
            bootstrap_metric_intervals(split_name, evaluators["B7"], evaluators[m], n_boot=n_boot, seed=seed)
        )
    interval_rows.extend(
        bootstrap_metric_intervals(split_name, evaluators["B7_MapRule"], evaluators["Gate54"], n_boot=n_boot, seed=seed)
    )

    pr_rows: List[Dict[str, object]] = []
    for m in pr_methods:
        for th in pr_thresholds:
            s = pr_totals[(m, th)].summary()
            pr_rows.append({"split": split_name, "method": m, "threshold": th, **s})

    write_csv(out_dir / f"scores_{split_name}.csv", scores_rows)
    write_csv(out_dir / f"frames_{split_name}.csv", frames_rows)
    write_csv(out_dir / f"env_{split_name}.csv", env_rows)
    write_csv(out_dir / f"env_frames_{split_name}.csv", env_frame_rows)
    write_csv(out_dir / f"stratum_{split_name}.csv", stratum_rows)
    write_csv(out_dir / f"episodes_{split_name}.csv", episode_rows)
    write_csv(out_dir / f"pairs_{split_name}.csv", pair_rows)
    write_csv(out_dir / f"intervals_{split_name}.csv", interval_rows)
    write_csv(out_dir / f"pr_curve_{split_name}.csv", pr_rows)

    if run_stress:
        stress_rows = [stress_evals[s].overall_row() for s in stress_names]
        stress_frames = [r for s in stress_names for r in stress_evals[s].frame_rows()]
        write_csv(out_dir / f"stress_{split_name}.csv", stress_rows)
        write_csv(out_dir / f"stress_frames_{split_name}.csv", stress_frames)

    return {
        "split": split_name,
        "episodes": len(entries),
        "methods": all_methods,
        "summary": {r["method"]: {"RMSE": r["RMSE"], "F1": r["F1"], "rms_gospa": r["rms_gospa"]} for r in scores_rows},
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run interface-aligned V11.5.4 full baselines on V11.3.1 HDF5 data.")
    ap.add_argument("--data", default=os.getenv("RADAR_DATA"), help="Path to V11.3.1 dataset root (contains manifest.json).")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for checkpoints, CSVs, and plots.")
    ap.add_argument("--splits", default="test,ood", help="Comma-separated evaluation splits (e.g. test,ood or val_dev,test,ood).")
    ap.add_argument("--max-train", type=int, default=0, help="Stratified cap on train episodes (0 = full split).")
    ap.add_argument("--max-val", type=int, default=0, help="Stratified cap on val episodes before val_select/cal/dev split (0 = full).")
    ap.add_argument("--max-test", type=int, default=0, help="Stratified cap on test episodes (0 = full).")
    ap.add_argument("--max-ood", type=int, default=0, help="Stratified cap on ood episodes (0 = full).")
    ap.add_argument("--workers", type=int, default=1, help="Number of CPU worker processes for feature extraction & evaluation.")
    ap.add_argument("--frontend", choices=["front51", "front50"], default="front51", help="Unified B7 frontend (front51 recommended).")
    ap.add_argument("--std-mode", choices=["fixed", "native"], default="fixed", help="EKF R std mode: fixed (V11.5.4 protocol) or native HDF5.")
    ap.add_argument("--seed", type=int, default=54, help="Master random seed.")
    ap.add_argument("--device", default="cpu", help="PyTorch training device (cpu or cuda:0).")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Load frozen checkpoints + choice_h5.json from an existing run dir (skips training).")
    ap.add_argument("--audit-only", action="store_true", help="Run E1 read-only manifest & HDF5 integrity audit and exit.")
    ap.add_argument("--audit-sample", type=int, default=200, help="Number of stratified episodes to scan during --audit-only (0 = all).")
    ap.add_argument("--b7-epochs", type=int, default=25)
    ap.add_argument("--res-epochs", type=int, default=16)
    ap.add_argument("--gate53-epochs", type=int, default=150)
    ap.add_argument("--gate54-epochs", type=int, default=100)
    ap.add_argument("--alphas", default="0.65,0.48,0.35", help="Continuity smoothing grid for val_dev tuning.")
    ap.add_argument("--cuts", default="0,0.25,0.4,0.55,0.7,0.85", help="Publication threshold grid for val_dev tuning.")
    ap.add_argument("--n-boot", type=int, default=5000, help="Sequence-level Bootstrap resamples.")
    ap.add_argument("--retrain-ablations", action=argparse.BooleanOptionalAction, default=True, help="Independently retrain NoEKF/NoMap/HeightOnly/BlockOnly/MirrorOnly.")
    ap.add_argument("--run-stress", action=argparse.BooleanOptionalAction, default=True, help="Run inference-time EKFOff/MapOff/MapShift/Always stress tests.")
    ap.add_argument("--run-latency", action=argparse.BooleanOptionalAction, default=True, help="Run batch=1 live wall-clock latency measurements.")
    ap.add_argument("--allow-incomplete", action="store_true", help="Allow partial manifests (e.g. manifest_30.json or unit tests).")
    ap.add_argument("--plot", action="store_true", help="Invoke plot_h5_frames.py automatically after evaluation.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.data:
        raise SystemExit("ERROR: pass --data or set RADAR_DATA environment variable.")

    torch.set_num_threads(int(os.getenv("V1155_TORCH_THREADS", "1")))
    out_dir = args.out.resolve()
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    man = bind_manifest(args.data, allow_incomplete=args.allow_incomplete)
    root = Path(man["root"])

    by_split: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": [], "ood": []}
    for ep in man["episodes"]:
        sp = str(ep["split"])
        if sp in by_split:
            by_split[sp].append(ep)

    train_eps = select_stratified_episodes(by_split["train"], args.max_train, seed=args.seed)
    val_eps = select_stratified_episodes(by_split["val"], args.max_val, seed=args.seed + 1)
    val_parts = partition_val_episodes(val_eps, seed=args.seed + 2)
    test_eps = select_stratified_episodes(by_split["test"], args.max_test, seed=args.seed + 3)
    ood_eps = select_stratified_episodes(by_split["ood"], args.max_ood, seed=args.seed + 4)

    if args.audit_only:
        run_dataset_audit(man, val_parts, out_dir, sample_limit=args.audit_sample, seed=args.seed)
        return

    print(
        f"Bound {root} | workers={args.workers} | train={len(train_eps)} val_select={len(val_parts['val_select'])} "
        f"val_cal={len(val_parts['val_cal'])} val_dev={len(val_parts['val_dev'])} "
        f"test={len(test_eps)} ood={len(ood_eps)}",
        flush=True,
    )

    std_override = B1_STD if args.std_mode == "fixed" else None
    b7_info: Dict[str, object] = {}
    res_info: Dict[str, object] = {}

    if args.ckpt_dir is not None:
        src_dir = args.ckpt_dir.resolve()
        ckpt_dir = src_dir / "checkpoints" if (src_dir / "checkpoints").is_dir() else src_dir
        choice_path = src_dir / "choice_h5.json"
        if not choice_path.is_file():
            choice_path = ckpt_dir.parent / "choice_h5.json"
        choice = json.loads(choice_path.read_text(encoding="utf-8"))
        best_alpha = float(choice["alpha"])
        best_cut = float(choice["cut"])
        best_mirror_cut = float(choice.get("mirror_rule_cut", 0.55))
        models, retrain_modes = load_models_from_dir(ckpt_dir, alpha=best_alpha, load_retrained=args.retrain_ablations)
        print(
            f"Loaded frozen checkpoints from {ckpt_dir} | alpha={best_alpha} cut={best_cut} "
            f"mirror_rule_cut={best_mirror_cut} retrained={len(retrain_modes)}",
            flush=True,
        )
    else:
        ckpt_dir = out_dir / "checkpoints"
        print("Stage 1/5: Training B7 Mix MLP...", flush=True)
        b7_mix, b7_info = train_b7_mix(
            root,
            train_eps,
            val_parts["val_select"],
            frontend=args.frontend,
            epochs=args.b7_epochs,
            seed=args.seed,
            device=args.device,
            workers=args.workers,
        )
        torch.save(b7_mix.state_dict(), ckpt_dir / "b7_mix.pt")
        print("  B7:", b7_info, flush=True)

        print("Stage 2/5: Training B3-B6 residual models...", flush=True)
        res_models, res_info = train_residual_models(
            root,
            train_eps,
            val_parts["val_select"],
            std_override=std_override,
            epochs=args.res_epochs,
            seed=args.seed,
            device=args.device,
            workers=args.workers,
        )
        for k, m in res_models.items():
            if k == "B3":
                torch.save(m, ckpt_dir / "B3.pt")
            else:
                torch.save(m.state_dict(), ckpt_dir / f"{k}.pt")
        print("  Residuals:", res_info, flush=True)

        print("Stage 3/5: Calibrating Gate53...", flush=True)
        gate53_net = train_gate53(
            root,
            val_parts["val_cal"],
            b7_mix,
            frontend=args.frontend,
            std_override=std_override,
            epochs=args.gate53_epochs,
            seed=args.seed,
            workers=args.workers,
        )
        torch.save(gate53_net.state_dict(), ckpt_dir / "gate53.pt")

        print("Stage 4/5: Calibrating & tuning Gate54 + B7_MapRule on val_cal / val_dev...", flush=True)
        alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
        cuts = [float(x) for x in args.cuts.split(",") if x.strip()]
        best_alpha, best_cut, best_mirror_cut, gate54_net, _ = tune_gate54_and_map_rule(
            root,
            val_parts["val_cal"],
            val_parts["val_dev"],
            b7_mix,
            alphas=alphas,
            cuts=cuts,
            frontend=args.frontend,
            std_override=std_override,
            epochs=args.gate54_epochs,
            seed=args.seed,
            device=args.device,
            workers=args.workers,
            out_dir=out_dir,
        )
        print(
            f"  Selected Gate54: alpha={best_alpha}, cut={best_cut} | B7_MapRule mirror_cut={best_mirror_cut}",
            flush=True,
        )

        models = {
            **res_models,
            "B7_mix": b7_mix,
            "Gate53": gate53_net,
            "Gate54": gate54_net,
        }

        retrain_modes = []
        if args.retrain_ablations:
            retrain_modes = [m for m in GATE54_MODES if m != "Gate54"]
            print(f"  Training {len(retrain_modes)} independent retrained ablations on val_cal...", flush=True)
            for m_name in retrain_modes:
                xm, dm, ym, lm = collect_gate54_samples(
                    root,
                    val_parts["val_cal"],
                    b7_mix,
                    alpha=best_alpha,
                    mode_name=m_name,
                    frontend=args.frontend,
                    std_override=std_override,
                    seed=args.seed,
                    workers=args.workers,
                )
                m_net = fit_gate54_net(xm, dm, ym, lm, epochs=args.gate54_epochs, seed=args.seed, device=args.device)
                models[m_name] = m_net
                torch.save(m_net.state_dict(), ckpt_dir / f"{m_name}.pt")

    print("Stage 5/5: Running frozen evaluation across splits...", flush=True)
    eval_split_map = {
        "val_dev": val_parts["val_dev"],
        "test": test_eps,
        "ood": ood_eps,
    }
    requested_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    split_reports = {}
    for sp in requested_splits:
        eps = eval_split_map.get(sp, [])
        if not eps:
            print(f"  Skipping split '{sp}' (0 episodes).", flush=True)
            continue
        split_reports[sp] = evaluate_split(
            root,
            sp,
            eps,
            models,
            ckpt_dir=ckpt_dir,
            alpha=best_alpha,
            cut=best_cut,
            mirror_rule_cut=best_mirror_cut,
            frontend=args.frontend,
            std_override=std_override,
            retrain_modes=retrain_modes,
            run_stress=args.run_stress,
            n_boot=args.n_boot,
            seed=args.seed,
            workers=args.workers,
            out_dir=out_dir,
        )
        if args.run_latency:
            lat_rows = measure_live_latency(
                root,
                eps,
                models,
                alpha=best_alpha,
                cut=best_cut,
                frontend=args.frontend,
                std_override=std_override,
            )
            write_csv(out_dir / f"latency_{sp}.csv", lat_rows)

    meta_out = {
        "git_commit": git_commit_hash(),
        "data_root": str(root),
        "config_hash": man.get("config_hash"),
        "schema_version": man.get("schema_version"),
        "complete_manifest": bool(man.get("complete", False)),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "split_counts": {
            "train": len(train_eps),
            "val_select": len(val_parts["val_select"]),
            "val_cal": len(val_parts["val_cal"]),
            "val_dev": len(val_parts["val_dev"]),
            "test": len(test_eps),
            "ood": len(ood_eps),
        },
        "selected_alpha": best_alpha,
        "selected_cut": best_cut,
        "selected_mirror_rule_cut": best_mirror_cut,
        "b7_train": b7_info,
        "res_train": res_info,
        "split_reports": split_reports,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    if args.plot:
        from plot_h5_frames import generate_all_plots  # noqa: E402

        generate_all_plots(out_dir, splits=[s for s in requested_splits if s in split_reports])

    print(f"Done in {meta_out['elapsed_sec']}s. Results saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
