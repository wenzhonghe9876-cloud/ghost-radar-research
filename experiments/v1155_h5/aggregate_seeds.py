"""Aggregate multi-seed V11.5.5 validation runs (mean +/- std across seeds).

Usage:
    python experiments/v1155_h5/aggregate_seeds.py \
        --dirs /path/to/seed54 /path/to/seed55 /path/to/seed56 \
        --out /path/to/multiseed_summary
"""

from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def aggregate_table(
    seed_dirs: Sequence[Path],
    filename: str,
    key_cols: Sequence[str],
    metric_cols: Sequence[str],
) -> List[Dict[str, object]]:
    buckets: Dict[Tuple[str, ...], Dict[str, List[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    key_order: List[Tuple[str, ...]] = []
    seen_keys = set()

    for d in seed_dirs:
        for r in read_csv(d / filename):
            key = tuple(str(r.get(k, "")) for k in key_cols)
            if key not in seen_keys:
                seen_keys.add(key)
                key_order.append(key)
            for m in metric_cols:
                raw = r.get(m, "")
                if raw != "" and raw is not None:
                    try:
                        val = float(raw)
                        if np.isfinite(val):
                            buckets[key][m].append(val)
                    except ValueError:
                        pass

    out: List[Dict[str, object]] = []
    for key in key_order:
        row: Dict[str, object] = {k: v for k, v in zip(key_cols, key)}
        row["n_seeds"] = len(seed_dirs)
        for m in metric_cols:
            vals = buckets[key].get(m, [])
            if vals:
                row[f"{m}_mean"] = float(np.mean(vals))
                row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            else:
                row[f"{m}_mean"] = ""
                row[f"{m}_std"] = ""
        out.append(row)
    return out


def aggregate_runs(seed_dirs: Sequence[Path], out_dir: Path, splits: Optional[Sequence[str]] = None) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if splits is None:
        splits = sorted({p.stem.replace("scores_", "") for d in seed_dirs for p in d.glob("scores_*.csv")})

    score_metrics = [
        "RMSE",
        "rms_gospa",
        "loc2",
        "miss2",
        "false2",
        "F1",
        "precision",
        "recall",
        "FP",
        "FP_ghost",
        "FP_clutter",
        "FN",
        "ghost_accept_rate",
        "ekf_duty",
        "IDSW",
        "track_breaks",
        "reid_switches",
        "max_miss_streak",
        "jerk_med",
    ]
    frame_metrics = ["RMSE", "rms_gospa", "F1", "precision", "recall", "fp_per_frame", "fp_ghost_per_frame", "fn_per_frame"]
    lat_metrics = ["mean_ms", "p50_ms", "p95_ms", "p99_ms", "over50_rate", "ekf_duty"]

    written: List[Path] = []
    for sp in splits:
        for fname, keys, metrics, out_name in [
            (f"scores_{sp}.csv", ("split", "method"), score_metrics, f"multiseed_scores_{sp}.csv"),
            (f"env_{sp}.csv", ("split", "method", "environment"), score_metrics[:14], f"multiseed_env_{sp}.csv"),
            (f"stress_{sp}.csv", ("split", "method"), score_metrics[:14], f"multiseed_stress_{sp}.csv"),
            (f"frames_{sp}.csv", ("split", "method", "t"), frame_metrics, f"multiseed_frames_{sp}.csv"),
            (f"latency_{sp}.csv", ("method",), lat_metrics, f"multiseed_latency_{sp}.csv"),
        ]:
            rows = aggregate_table(seed_dirs, fname, keys, metrics)
            if rows:
                dest = out_dir / out_name
                write_csv(dest, rows)
                written.append(dest)
    print(f"Aggregated {len(seed_dirs)} seeds into {len(written)} CSVs under {out_dir}", flush=True)
    return written


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Aggregate multi-seed V11.5.5 HDF5 validation CSVs.")
    ap.add_argument("--dirs", nargs="+", required=True, type=Path, help="Seed output directories.")
    ap.add_argument("--out", required=True, type=Path, help="Destination directory for mean+/-std summaries.")
    ap.add_argument("--splits", default="", help="Optional comma-separated splits (default: auto-detect).")
    args = ap.parse_args(argv)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()] or None
    aggregate_runs([d.resolve() for d in args.dirs], args.out.resolve(), splits=splits)


if __name__ == "__main__":
    main()
