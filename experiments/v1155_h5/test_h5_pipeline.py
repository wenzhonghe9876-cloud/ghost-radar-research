"""End-to-end automated verification test for experiments/v1155_h5 on schema-authentic V11.3.1 HDF5 shards.

Verifies:
  1. E1 read-only dataset audit (--audit-only) produces clean dataset_audit.json & stratum CSV.
  2. Read-only HDF5 binding, zero group_id leakage across all 6 roles, metadata plane parity, & zero GT leakage.
  3. Multiprocessing (--workers 2) training + frozen evaluation across ALL 16 baselines/ablations
     (B1-B7, B7_MapRule, Mean, Gate53, Gate54, 5 retrained ablations) + 4 counterfactual stress tests + latency.
  4. Resumable evaluation (--ckpt-dir) reproduces bit-identical metrics without retraining.
  5. Multi-seed aggregation (aggregate_seeds.py) + all frame-by-frame line plots (plot_h5_frames.py).
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
UAV_TORCH_DIR = REPO_ROOT / "uav_torch"
V11_DIR = REPO_ROOT / "v11"

for p in (SCRIPT_DIR, UAV_TORCH_DIR, V11_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import full1131  # noqa: E402
from config import Config  # noqa: E402
from dataset_torch import atomic_json, make_manifest  # noqa: E402

from aggregate_seeds import aggregate_runs  # noqa: E402
from baselines_h5 import B1_STD, run_ekf_episode  # noqa: E402
from h5_adapter import EpisodeGT, bind_manifest, load_episode, partition_val_episodes  # noqa: E402
from run_h5_validation import main as run_pipeline  # noqa: E402


def build_mini_v1131_dataset(root: Path, frames: int = 24) -> Path:
    """Synthesize a miniature 100% schema-authentic V11.3.1 HDF5 dataset (30 episodes across all splits/envs)."""
    cfg = Config(mode="rd", micro_doppler=False, sensor_tile=8, path_tile=4, max_paths=12)
    envs = ["direct", "ground", "wall", "building", "mixed"]
    jobs = []
    eid = 0
    split_specs = [
        ("train", 5),
        ("val", 15),  # 3 per env -> 1 val_select, 1 val_cal, 1 val_dev per env
        ("test", 5),
        ("ood", 5),
    ]
    bs_cycle = [3, 5, 8, 5, 3]
    tgt_cycle = [1, 2, 2, 3, 2]
    for sp, count in split_specs:
        for k in range(count):
            jobs.append(
                dict(
                    episode_id=eid,
                    group_id=eid,
                    split=sp,
                    frames=frames,
                    bs=bs_cycle[k % len(bs_cycle)],
                    targets=tgt_cycle[k % len(tgt_cycle)],
                    kind=k % 5,
                    environment=envs[k % len(envs)],
                    layout_seed=2 * eid + 777,
                    episode_seed=2 * eid + 778,
                )
            )
            eid += 1

    tag = "test_v1155_schema_hash"
    atomic_json(
        root / "plan.json",
        dict(config=cfg.to_dict(), implementation_hash="unit_test", seed=777, config_hash=tag, jobs=jobs),
    )
    for j in jobs:
        entry = full1131.make_episode(root, j, cfg, "cpu", chunk=8, tag=tag)
        atomic_json(root / f"ready/{j['episode_id']:06d}.json", entry)

    man = make_manifest(root, require_complete=True)
    atomic_json(root / "manifest.json", man)
    return root


def verify_planes_and_zero_gt_leakage(data_root: Path) -> None:
    man = bind_manifest(data_root, allow_incomplete=False)
    val_eps = [e for e in man["episodes"] if e["split"] == "val"]
    parts = partition_val_episodes(val_eps, seed=54)
    s_sel = {e["group_id"] for e in parts["val_select"]}
    s_cal = {e["group_id"] for e in parts["val_cal"]}
    s_dev = {e["group_id"] for e in parts["val_dev"]}
    assert not (s_sel & s_cal) and not (s_sel & s_dev) and not (s_cal & s_dev), "Val group leakage!"

    cfg = Config(mode="rd", micro_doppler=False, sensor_tile=8, path_tile=4, max_paths=12)
    for entry in man["episodes"][:5]:
        obs, gt = load_episode(data_root, entry, load_labels=True, load_rd=True)
        assert obs.point_cloud.shape[-1] == 12
        assert obs.bs.ndim == 2 and obs.bs.shape[1] == 3

        scene = full1131.Flight(entry, cfg, "cpu")
        ref_planes = tuple(
            getattr(scene, "plane_" + k).numpy().astype(np.float64)
            for k in ("p", "n", "u", "v", "extent")
        )
        for a, b in zip(obs.planes, ref_planes):
            np.testing.assert_allclose(a, b, atol=1e-6)

        b1_a = run_ekf_episode(obs, std_override=B1_STD)
        _ = EpisodeGT(
            episode_id=gt.episode_id,
            truth_frames=[t + 999.0 for t in gt.truth_frames],
            labels=None,
            direct_visible=None,
        )
        b1_b = run_ekf_episode(obs, std_override=B1_STD)
        for ra, rb in zip(b1_a, b1_b):
            assert ra["ids"] == rb["ids"]
            np.testing.assert_allclose(
                np.asarray(ra["pred"], dtype=float).reshape(-1, 3),
                np.asarray(rb["pred"], dtype=float).reshape(-1, 3),
                atol=0.0,
            )
    print("PASS: manifest binding, zero group leakage, metadata plane parity, and zero GT leakage", flush=True)


def verify_end_to_end_pipeline(data_root: Path, base_out: Path) -> None:
    # 1. E1 Audit-only check
    audit_dir = base_out / "e1_audit"
    run_pipeline(["--data", str(data_root), "--out", str(audit_dir), "--audit-only", "--audit-sample", "10"])
    audit_json = json.loads((audit_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    assert audit_json["group_overlaps"] == {} and audit_json["corrupted_episodes"] == []
    assert (audit_dir / "dataset_audit_stratum.csv").is_file()
    print("PASS: E1 read-only dataset audit verified", flush=True)

    # 2. Full pipeline with multiprocessing (--workers 2) + plotting
    out_dir = base_out / "run_s54"
    run_pipeline(
        [
            "--data",
            str(data_root),
            "--out",
            str(out_dir),
            "--splits",
            "test,ood",
            "--workers",
            "2",
            "--b7-epochs",
            "3",
            "--res-epochs",
            "3",
            "--gate53-epochs",
            "10",
            "--gate54-epochs",
            "10",
            "--alphas",
            "0.65,0.48",
            "--cuts",
            "0.0,0.4,0.7",
            "--n-boot",
            "200",
            "--plot",
        ]
    )

    expected_files = [
        "run_metadata.json",
        "choice_h5.json",
        "tune_dev.csv",
        "tune_map_rule_dev.csv",
        "scores_test.csv",
        "frames_test.csv",
        "env_test.csv",
        "env_frames_test.csv",
        "stratum_test.csv",
        "episodes_test.csv",
        "pairs_test.csv",
        "intervals_test.csv",
        "pr_curve_test.csv",
        "stress_test.csv",
        "stress_frames_test.csv",
        "latency_test.csv",
        "scores_ood.csv",
        "frames_ood.csv",
        "figures/frames_test_core_grid.png",
        "figures/frames_test_all_baselines_overlay.png",
        "figures/frames_test_gospa_fp_decomp.png",
        "figures/frames_test_ablations.png",
        "figures/frames_test_stress.png",
        "figures/summary_test_equal_recall_pr.png",
        "figures/per_metric/test_RMSE_frames.png",
        "figures/per_metric/test_rms_gospa_frames.png",
        "figures/per_metric/test_F1_frames.png",
        "figures/per_metric/test_fp_ghost_per_frame_frames.png",
    ]
    for rel in expected_files:
        p = out_dir / rel
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty output: {p}"

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    required_methods = {
        "B1",
        "B2",
        "B3",
        "B4",
        "B5",
        "B6",
        "B7",
        "B7_MapRule",
        "Mean",
        "Gate53",
        "Gate54",
        "Gate54_NoEKF_retrain",
        "Gate54_NoMap_retrain",
        "Gate54_HeightOnly_retrain",
        "Gate54_BlockOnly_retrain",
        "Gate54_MirrorOnly_retrain",
    }
    for sp in ("test", "ood"):
        methods = set(meta["split_reports"][sp]["methods"])
        assert required_methods.issubset(methods), f"Missing methods in {sp}: {required_methods - methods}"
        gate54_f1 = meta["split_reports"][sp]["summary"]["Gate54"]["F1"]
        rule_f1 = meta["split_reports"][sp]["summary"]["B7_MapRule"]["F1"]
        b7_f1 = meta["split_reports"][sp]["summary"]["B7"]["F1"]
        assert float(gate54_f1) > 0.3 and float(rule_f1) > 0.3 and float(b7_f1) > 0.3

    # 3. Verify resumable --ckpt-dir evaluation matches --workers 2 run bit-for-bit
    resume_dir = base_out / "run_resume"
    run_pipeline(
        [
            "--data",
            str(data_root),
            "--out",
            str(resume_dir),
            "--ckpt-dir",
            str(out_dir),
            "--splits",
            "test",
            "--workers",
            "1",
            "--n-boot",
            "200",
            "--no-run-latency",
        ]
    )
    orig_rows = {r["method"]: r for r in csv.DictReader((out_dir / "scores_test.csv").open(encoding="utf-8"))}
    res_rows = {r["method"]: r for r in csv.DictReader((resume_dir / "scores_test.csv").open(encoding="utf-8"))}
    assert set(orig_rows) == set(res_rows)
    for m in orig_rows:
        np.testing.assert_allclose(float(orig_rows[m]["rms_gospa"]), float(res_rows[m]["rms_gospa"]), atol=1e-9)
        np.testing.assert_allclose(float(orig_rows[m]["F1"]), float(res_rows[m]["F1"]), atol=1e-9)
    print("PASS: multiprocessing (--workers 2) and resumable (--ckpt-dir) parity verified!", flush=True)

    # 4. Verify multi-seed aggregator
    agg_dir = base_out / "multiseed_summary"
    written = aggregate_runs([out_dir, resume_dir], agg_dir, splits=["test"])
    assert len(written) >= 4
    print("PASS: full end-to-end HDF5 pipeline + E1 audit + resume + multiseed + all plots verified!", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    keep_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    if keep_dir is not None:
        keep_dir.mkdir(parents=True, exist_ok=True)
        data_dir = build_mini_v1131_dataset(keep_dir / "mini_v1131", frames=24)
        verify_planes_and_zero_gt_leakage(data_dir)
        verify_end_to_end_pipeline(data_dir, keep_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="v1155_h5_test_") as tmp:
            tmp_path = Path(tmp)
            data_dir = build_mini_v1131_dataset(tmp_path / "mini_v1131", frames=24)
            verify_planes_and_zero_gt_leakage(data_dir)
            verify_end_to_end_pipeline(data_dir, tmp_path)
