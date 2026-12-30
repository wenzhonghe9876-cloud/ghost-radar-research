"""Frame-by-frame multi-baseline, multi-metric line-plot visualization for V11.5.5 HDF5 validation.

Generates publication-ready frame-by-frame line plots across all baselines and metrics:
  1. Core 3-group x 6-metric grid (B1-B3 | B4-B6 | B7/Mean/Gate53/Gate54)
  2. All-baselines overlay (6 synchronized per-frame subplots)
  3. GOSPA & Ghost/Clutter FP decomposition over frames
  4. Independent retrained ablation frame curves (NoEKF/NoMap/HeightOnly/BlockOnly/MirrorOnly)
  5. Counterfactual stress test frame curves (EKFOff/MapOff/MapShift/Always)
  6. Per-environment (direct/ground/wall/building/mixed) faceted frame curves
  7. Standalone high-res frame-by-frame figure for every single metric
  8. Equal-recall Precision-Recall & Recall-GOSPA curves

Usage:
    python experiments/v1155_h5/plot_h5_frames.py --dir /path/to/run_output
    python experiments/v1155_h5/plot_h5_frames.py --dir /path/to/run_output --splits test,ood --smooth 5 --pdf
    python experiments/v1155_h5/plot_h5_frames.py --legacy-csv experiments/v1153/frames54.csv --out ./legacy_figs
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np


CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]

METRIC_LABELS_ZH: Dict[str, str] = {
    "RMSE": "匹配位置 RMSE (m) ↓",
    "rms_gospa": "RMS GOSPA (m) ↓",
    "F1": "F1 ↑",
    "precision": "精确率 Precision ↑",
    "recall": "召回率 Recall ↑",
    "loc2": "GOSPA 定位代价 loc² (m²) ↓",
    "miss2": "GOSPA 漏检代价 miss² (m²) ↓",
    "false2": "GOSPA 虚警代价 false² (m²) ↓",
    "fp_per_frame": "每帧总误报 FP/帧 ↓",
    "fp_ghost_per_frame": "每帧鬼影误报 FP_ghost/帧 ↓",
    "fp_clutter_per_frame": "每帧杂波误报 FP_clutter/帧 ↓",
    "fn_per_frame": "每帧漏检 FN/帧 ↓",
    "ghost_accept_rate": "鬼影误接纳率 ↓",
    "ghost_fp_share": "鬼影占误报比例",
    "ekf_duty": "EKF 触发启用比例",
}

METRIC_LABELS_EN: Dict[str, str] = {
    "RMSE": "Matched 3D RMSE (m) ↓",
    "rms_gospa": "RMS GOSPA (m) ↓",
    "F1": "F1 Score ↑",
    "precision": "Precision ↑",
    "recall": "Recall ↑",
    "loc2": "GOSPA Loc² (m²) ↓",
    "miss2": "GOSPA Miss² (m²) ↓",
    "false2": "GOSPA False² (m²) ↓",
    "fp_per_frame": "Total FP / Frame ↓",
    "fp_ghost_per_frame": "Ghost FP / Frame ↓",
    "fp_clutter_per_frame": "Clutter FP / Frame ↓",
    "fn_per_frame": "FN / Frame ↓",
    "ghost_accept_rate": "Ghost False-Accept Rate ↓",
    "ghost_fp_share": "Ghost Share of FP",
    "ekf_duty": "EKF Activation Duty",
}

METHOD_STYLES: Dict[str, Tuple[str, str, float]] = {
    "B1": ("#4d6475", "-", 1.7),
    "B2": ("#8c9aa6", "--", 1.6),
    "B3": ("#2b8a57", ":", 1.8),
    "B4": ("#c47e18", "-.", 1.6),
    "B5": ("#d65f2b", "--", 1.8),
    "B6": ("#9c4d97", ":", 1.7),
    "B7": ("#1565c0", "-", 2.2),
    "B7_MapRule": ("#00838f", "-.", 2.0),
    "Mean": ("#6d7f8f", "-.", 1.5),
    "Gate53": ("#e07b24", "--", 1.9),
    "Gate54": ("#00796b", "-", 2.4),
    "Gate54_NoEKF_retrain": ("#c62828", "--", 2.0),
    "Gate54_NoMap_retrain": ("#6a1b9a", ":", 2.0),
    "Gate54_HeightOnly_retrain": ("#ad6800", "-.", 1.8),
    "Gate54_BlockOnly_retrain": ("#2e7d32", "--", 1.8),
    "Gate54_MirrorOnly_retrain": ("#0277bd", ":", 1.8),
    "EKFOff": ("#c62828", "--", 2.0),
    "MapOff": ("#6a1b9a", ":", 2.0),
    "MapShift": ("#ef6c00", "-.", 2.0),
    "Always": ("#455a64", "--", 1.8),
    "NoMap": ("#6a1b9a", ":", 2.0),
    "NoEKF": ("#c62828", "--", 2.0),
    "Gate": ("#e07b24", "--", 1.9),
}

DISPLAY_NAMES: Dict[str, str] = {
    "B7_MapRule": "B7+地图规则",
    "Gate54_NoEKF_retrain": "NoEKF(重训)",
    "Gate54_NoMap_retrain": "NoMap(重训)",
    "Gate54_HeightOnly_retrain": "仅高度(重训)",
    "Gate54_BlockOnly_retrain": "仅穿越(重训)",
    "Gate54_MirrorOnly_retrain": "仅镜像(重训)",
}

DISPLAY_NAMES_EN: Dict[str, str] = {
    "B7_MapRule": "B7+MapRule",
    "Gate54_NoEKF_retrain": "NoEKF (retrain)",
    "Gate54_NoMap_retrain": "NoMap (retrain)",
    "Gate54_HeightOnly_retrain": "HeightOnly (retrain)",
    "Gate54_BlockOnly_retrain": "BlockOnly (retrain)",
    "Gate54_MirrorOnly_retrain": "MirrorOnly (retrain)",
}


def setup_matplotlib(lang: str = "auto") -> str:
    """Configure clean styling and CJK font with graceful fallback to English."""
    use_zh = lang in ("auto", "zh")
    found_font = None
    if use_zh:
        for fpath in CJK_FONT_CANDIDATES:
            if Path(fpath).is_file():
                found_font = fpath
                break
    if found_font is not None:
        fontManager.addfont(found_font)
        fp = FontProperties(fname=found_font)
        plt.rcParams["font.family"] = fp.get_name()
        plt.rcParams["axes.unicode_minus"] = False
        effective_lang = "zh"
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
        effective_lang = "en"

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.0,
        }
    )
    return effective_lang


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_float(val: object) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def smooth_series(y: np.ndarray, window: int) -> np.ndarray:
    """NaN-aware centered moving average for optional visual smoothing."""
    if window <= 1 or len(y) < window:
        return y
    out = np.full_like(y, np.nan, dtype=np.float64)
    half = window // 2
    for i in range(len(y)):
        lo = max(0, i - half)
        hi = min(len(y), i + half + 1)
        seg = y[lo:hi]
        valid = seg[np.isfinite(seg)]
        if len(valid) > 0:
            out[i] = float(np.mean(valid))
    return out


def style_for(method: str, idx: int = 0) -> Tuple[str, str, float]:
    if method in METHOD_STYLES:
        return METHOD_STYLES[method]
    fallback_colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    fallback_ls = ["-", "--", ":", "-."]
    return fallback_colors[idx % len(fallback_colors)], fallback_ls[idx % len(fallback_ls)], 1.7


def label_for_method(method: str, lang: str) -> str:
    if lang == "zh":
        return DISPLAY_NAMES.get(method, method)
    return DISPLAY_NAMES_EN.get(method, method)


def label_for_metric(metric: str, lang: str) -> str:
    table = METRIC_LABELS_ZH if lang == "zh" else METRIC_LABELS_EN
    return table.get(metric, metric)


def series_for(rows: Sequence[Dict[str, str]], method: str, metric: str) -> Tuple[np.ndarray, np.ndarray]:
    sub = [r for r in rows if r["method"] == method]
    sub.sort(key=lambda r: int(r["t"]))
    xs = np.array([int(r["t"]) for r in sub], dtype=np.int64)
    ys = np.array([parse_float(r.get(metric, "")) for r in sub], dtype=np.float64)
    return xs, ys


def plot_curve(ax, xs: np.ndarray, ys: np.ndarray, method: str, lang: str, smooth: int, idx: int = 0) -> None:
    if len(xs) == 0:
        return
    color, ls, lw = style_for(method, idx)
    lbl = label_for_method(method, lang)
    if smooth > 1:
        ax.plot(xs, ys, ls, color=color, lw=max(0.8, lw * 0.45), alpha=0.25)
        ys_s = smooth_series(ys, smooth)
        ax.plot(xs, ys_s, ls, color=color, lw=lw, label=lbl)
    else:
        ax.plot(xs, ys, ls, color=color, lw=lw, label=lbl)


def save_figure(fig, base_path: Path, dpi: int = 180, save_pdf: bool = False) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.16)
    if save_pdf:
        fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def plot_core_grid(
    rows: Sequence[Dict[str, str]],
    split_name: str,
    out_dir: Path,
    lang: str,
    smooth: int,
    dpi: int,
    save_pdf: bool,
) -> Optional[Path]:
    available = {r["method"] for r in rows}
    groups = [
        [m for m in ("B1", "B2", "B3") if m in available],
        [m for m in ("B4", "B5", "B6") if m in available],
        [m for m in ("B7", "B7_MapRule", "Gate53", "Gate54", "Gate") if m in available],
    ]
    groups = [g for g in groups if g]
    if not groups:
        return None

    sample_keys = set(rows[0].keys())
    candidate_metrics = ["RMSE", "rms_gospa", "F1", "precision", "recall"]
    if "fp_ghost_per_frame" in sample_keys:
        candidate_metrics.append("fp_ghost_per_frame")
    elif "FP" in sample_keys:
        candidate_metrics.append("FP")
    metrics = [m for m in candidate_metrics if m in sample_keys]

    fig, axes = plt.subplots(
        len(metrics),
        len(groups),
        figsize=(5.4 * len(groups), 2.55 * len(metrics) + 1.1),
        sharex=True,
        sharey="row",
        layout="constrained",
        squeeze=False,
    )
    for col, names in enumerate(groups):
        for r_idx, metric in enumerate(metrics):
            ax = axes[r_idx, col]
            for i, m in enumerate(names):
                xs, ys = series_for(rows, m, metric)
                plot_curve(ax, xs, ys, m, lang, smooth, idx=i)
            if col == 0:
                ax.set_ylabel(label_for_metric(metric, lang))
        axes[0, col].legend(ncol=min(4, len(names)), loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
        axes[-1, col].set_xlabel("帧序号 (20 Hz)" if lang == "zh" else "Frame Index (20 Hz)")

    title = (
        f"{split_name.upper()} 集 · 全基线多指标逐帧对比（零匹配处 RMSE 留空）"
        if lang == "zh"
        else f"{split_name.upper()} Split · Core Multi-Baseline Frame-by-Frame Comparison"
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    out_path = out_dir / f"frames_{split_name}_core_grid"
    save_figure(fig, out_path, dpi=dpi, save_pdf=save_pdf)
    return out_path.with_suffix(".png")


def plot_all_baselines_overlay(
    rows: Sequence[Dict[str, str]],
    split_name: str,
    out_dir: Path,
    lang: str,
    smooth: int,
    dpi: int,
    save_pdf: bool,
) -> Optional[Path]:
    available = {r["method"] for r in rows}
    methods = [
        m
        for m in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B7_MapRule", "Mean", "Gate53", "Gate54")
        if m in available
    ]
    if not methods:
        methods = sorted(available)

    sample_keys = set(rows[0].keys())
    metrics = [m for m in ("RMSE", "rms_gospa", "F1", "precision", "recall", "fp_per_frame") if m in sample_keys]
    if len(metrics) < 6 and "FP" in sample_keys and "fp_per_frame" not in metrics:
        metrics.append("FP")
    if not metrics:
        return None

    ncols = 2
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(14.5, 3.3 * nrows + 1.2),
        sharex=True,
        layout="constrained",
        squeeze=False,
    )
    for idx, metric in enumerate(metrics):
        ax = axes[idx // ncols, idx % ncols]
        for j, m in enumerate(methods):
            xs, ys = series_for(rows, m, metric)
            plot_curve(ax, xs, ys, m, lang, smooth, idx=j)
        ax.set_ylabel(label_for_metric(metric, lang))
        ax.set_title(label_for_metric(metric, lang))
        if idx // ncols == nrows - 1:
            ax.set_xlabel("帧序号 (20 Hz)" if lang == "zh" else "Frame Index (20 Hz)")

    for extra in range(len(metrics), nrows * ncols):
        axes[extra // ncols, extra % ncols].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=min(5, len(methods)),
        frameon=False,
    )
    title = (
        f"{split_name.upper()} 集 · 全部基线同图逐帧折线总览"
        if lang == "zh"
        else f"{split_name.upper()} Split · All Baselines Frame-by-Frame Overlay"
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    out_path = out_dir / f"frames_{split_name}_all_baselines_overlay"
    save_figure(fig, out_path, dpi=dpi, save_pdf=save_pdf)
    return out_path.with_suffix(".png")


def plot_gospa_and_fp_decomp(
    rows: Sequence[Dict[str, str]],
    split_name: str,
    out_dir: Path,
    lang: str,
    smooth: int,
    dpi: int,
    save_pdf: bool,
) -> Optional[Path]:
    sample_keys = set(rows[0].keys())
    metrics = [
        m
        for m in ("loc2", "miss2", "false2", "fp_ghost_per_frame", "fp_clutter_per_frame", "fn_per_frame")
        if m in sample_keys
    ]
    if len(metrics) < 3:
        return None
    available = {r["method"] for r in rows}
    methods = [
        m
        for m in ("B1", "B5", "B7", "B7_MapRule", "Gate53", "Gate54", "Gate54_NoEKF_retrain", "Gate54_NoMap_retrain")
        if m in available
    ]
    if not methods:
        return None

    ncols = 3
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(15.5, 3.4 * nrows + 1.0),
        sharex=True,
        layout="constrained",
        squeeze=False,
    )
    for idx, metric in enumerate(metrics):
        ax = axes[idx // ncols, idx % ncols]
        for j, m in enumerate(methods):
            xs, ys = series_for(rows, m, metric)
            plot_curve(ax, xs, ys, m, lang, smooth, idx=j)
        ax.set_ylabel(label_for_metric(metric, lang))
        ax.set_title(label_for_metric(metric, lang))
        if idx // ncols == nrows - 1:
            ax.set_xlabel("帧序号 (20 Hz)" if lang == "zh" else "Frame Index (20 Hz)")

    for extra in range(len(metrics), nrows * ncols):
        axes[extra // ncols, extra % ncols].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(7, len(methods)), frameon=False)
    title = (
        f"{split_name.upper()} 集 · GOSPA 分量与鬼影/杂波误报逐帧拆解"
        if lang == "zh"
        else f"{split_name.upper()} Split · Frame-by-Frame GOSPA & Ghost/Clutter FP Decomposition"
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    out_path = out_dir / f"frames_{split_name}_gospa_fp_decomp"
    save_figure(fig, out_path, dpi=dpi, save_pdf=save_pdf)
    return out_path.with_suffix(".png")


def plot_group_comparison(
    rows: Sequence[Dict[str, str]],
    methods: Sequence[str],
    split_name: str,
    tag: str,
    title_zh: str,
    title_en: str,
    out_dir: Path,
    lang: str,
    smooth: int,
    dpi: int,
    save_pdf: bool,
) -> Optional[Path]:
    available = {r["method"] for r in rows}
    present = [m for m in methods if m in available]
    if len(present) < 2:
        return None

    sample_keys = set(rows[0].keys())
    metrics = [
        m
        for m in ("RMSE", "rms_gospa", "F1", "precision", "recall", "fp_ghost_per_frame")
        if m in sample_keys
    ]
    if not metrics:
        return None

    ncols = 2
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(14.5, 3.2 * nrows + 1.1),
        sharex=True,
        layout="constrained",
        squeeze=False,
    )
    for idx, metric in enumerate(metrics):
        ax = axes[idx // ncols, idx % ncols]
        for j, m in enumerate(present):
            xs, ys = series_for(rows, m, metric)
            plot_curve(ax, xs, ys, m, lang, smooth, idx=j)
        ax.set_ylabel(label_for_metric(metric, lang))
        ax.set_title(label_for_metric(metric, lang))
        if idx // ncols == nrows - 1:
            ax.set_xlabel("帧序号 (20 Hz)" if lang == "zh" else "Frame Index (20 Hz)")

    for extra in range(len(metrics), nrows * ncols):
        axes[extra // ncols, extra % ncols].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(4, len(present)), frameon=False)
    fig.suptitle(title_zh if lang == "zh" else title_en, fontsize=14, fontweight="bold")
    out_path = out_dir / f"frames_{split_name}_{tag}"
    save_figure(fig, out_path, dpi=dpi, save_pdf=save_pdf)
    return out_path.with_suffix(".png")


def plot_by_environment(
    env_frame_rows: Sequence[Dict[str, str]],
    split_name: str,
    out_dir: Path,
    lang: str,
    smooth: int,
    dpi: int,
    save_pdf: bool,
) -> List[Path]:
    if not env_frame_rows:
        return []
    envs = sorted({r["environment"] for r in env_frame_rows})
    available = {r["method"] for r in env_frame_rows}
    methods = [m for m in ("B1", "B5", "B7", "B7_MapRule", "Gate53", "Gate54", "Gate54_NoEKF_retrain") if m in available]
    if not methods or not envs:
        return []

    sample_keys = set(env_frame_rows[0].keys())
    metrics = [m for m in ("RMSE", "rms_gospa", "F1", "recall", "fp_ghost_per_frame") if m in sample_keys]
    created: List[Path] = []

    for metric in metrics:
        fig, axes = plt.subplots(
            1,
            len(envs),
            figsize=(3.6 * len(envs), 3.9),
            sharex=True,
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for col, env in enumerate(envs):
            ax = axes[0, col]
            sub = [r for r in env_frame_rows if r["environment"] == env]
            for j, m in enumerate(methods):
                xs, ys = series_for(sub, m, metric)
                plot_curve(ax, xs, ys, m, lang, smooth, idx=j)
            ax.set_title(env)
            ax.set_xlabel("帧序号" if lang == "zh" else "Frame")
            if col == 0:
                ax.set_ylabel(label_for_metric(metric, lang))

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(methods), frameon=False)
        title = (
            f"{split_name.upper()} 集 · 五类环境逐帧对比：{label_for_metric(metric, lang)}"
            if lang == "zh"
            else f"{split_name.upper()} Split · Per-Environment Frame Curves: {label_for_metric(metric, lang)}"
        )
        fig.suptitle(title, fontsize=13, fontweight="bold")
        out_path = out_dir / f"frames_{split_name}_by_env_{metric}"
        save_figure(fig, out_path, dpi=dpi, save_pdf=save_pdf)
        created.append(out_path.with_suffix(".png"))
    return created


def plot_standalone_per_metric(
    rows: Sequence[Dict[str, str]],
    split_name: str,
    out_dir: Path,
    lang: str,
    smooth: int,
    dpi: int,
    save_pdf: bool,
    requested_metrics: Optional[Sequence[str]] = None,
) -> List[Path]:
    """Export one standalone high-resolution frame-by-frame line plot per metric."""
    sample_keys = set(rows[0].keys())
    default_metrics = [
        "RMSE",
        "rms_gospa",
        "F1",
        "precision",
        "recall",
        "loc2",
        "miss2",
        "false2",
        "fp_per_frame",
        "fp_ghost_per_frame",
        "fp_clutter_per_frame",
        "fn_per_frame",
        "ghost_accept_rate",
        "ekf_duty",
    ]
    metrics = [m for m in (requested_metrics or default_metrics) if m in sample_keys]
    available = {r["method"] for r in rows}
    methods = [
        m
        for m in (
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
        )
        if m in available
    ]
    if not methods:
        methods = sorted(available)

    per_dir = out_dir / "per_metric"
    created: List[Path] = []
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(10.5, 4.6), layout="constrained")
        for j, m in enumerate(methods):
            xs, ys = series_for(rows, m, metric)
            plot_curve(ax, xs, ys, m, lang, smooth, idx=j)
        ax.set_xlabel("帧序号 (20 Hz)" if lang == "zh" else "Frame Index (20 Hz)")
        ax.set_ylabel(label_for_metric(metric, lang))
        ax.set_title(
            f"{split_name.upper()} 集 · 各基线逐帧折线图 — {label_for_metric(metric, lang)}"
            if lang == "zh"
            else f"{split_name.upper()} Split · Per-Frame Comparison — {label_for_metric(metric, lang)}"
        )
        ax.legend(ncol=min(4, len(methods)), loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
        out_path = per_dir / f"{split_name}_{metric}_frames"
        save_figure(fig, out_path, dpi=dpi, save_pdf=save_pdf)
        created.append(out_path.with_suffix(".png"))
    return created


def plot_equal_recall_pr(
    pr_rows: Sequence[Dict[str, str]],
    split_name: str,
    out_dir: Path,
    lang: str,
    dpi: int,
    save_pdf: bool,
) -> Optional[Path]:
    if not pr_rows:
        return None
    methods = sorted({r["method"] for r in pr_rows})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained")

    for j, m in enumerate(methods):
        sub = [r for r in pr_rows if r["method"] == m]
        rec = np.array([parse_float(r.get("recall")) for r in sub])
        prec = np.array([parse_float(r.get("precision")) for r in sub])
        gospa = np.array([parse_float(r.get("rms_gospa")) for r in sub])
        ok_pr = np.isfinite(rec) & np.isfinite(prec)
        ok_g = np.isfinite(rec) & np.isfinite(gospa)
        color, ls, lw = style_for(m, j)
        lbl = label_for_method(m, lang)
        if np.any(ok_pr):
            order = np.argsort(rec[ok_pr])
            axes[0].plot(rec[ok_pr][order], prec[ok_pr][order], ls, marker="o", ms=3.5, color=color, lw=lw, label=lbl)
        if np.any(ok_g):
            order = np.argsort(rec[ok_g])
            axes[1].plot(rec[ok_g][order], gospa[ok_g][order], ls, marker="o", ms=3.5, color=color, lw=lw, label=lbl)

    axes[0].set_xlabel("召回率 Recall ↑" if lang == "zh" else "Recall ↑")
    axes[0].set_ylabel("精确率 Precision ↑" if lang == "zh" else "Precision ↑")
    axes[0].set_title("等召回精确率–召回率曲线" if lang == "zh" else "Equal-Recall Precision–Recall Curve")
    axes[1].set_xlabel("召回率 Recall ↑" if lang == "zh" else "Recall ↑")
    axes[1].set_ylabel("RMS GOSPA (m) ↓")
    axes[1].set_title("等召回 RMS GOSPA 折中曲线" if lang == "zh" else "Equal-Recall RMS GOSPA Trade-off")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)

    out_path = out_dir / f"summary_{split_name}_equal_recall_pr"
    save_figure(fig, out_path, dpi=dpi, save_pdf=save_pdf)
    return out_path.with_suffix(".png")


def generate_all_plots(
    run_dir: Path,
    splits: Optional[Sequence[str]] = None,
    *,
    smooth: int = 1,
    dpi: int = 180,
    save_pdf: bool = False,
    lang: str = "auto",
    metrics: Optional[Sequence[str]] = None,
) -> List[Path]:
    """Generate all frame-by-frame line plots for every split CSV found under run_dir."""
    eff_lang = setup_matplotlib(lang)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if splits is None:
        splits = [p.stem.replace("frames_", "") for p in sorted(run_dir.glob("frames_*.csv"))]

    generated: List[Path] = []
    for sp in splits:
        rows = read_csv_rows(run_dir / f"frames_{sp}.csv")
        if not rows:
            continue

        for p in (
            plot_core_grid(rows, sp, fig_dir, eff_lang, smooth, dpi, save_pdf),
            plot_all_baselines_overlay(rows, sp, fig_dir, eff_lang, smooth, dpi, save_pdf),
            plot_gospa_and_fp_decomp(rows, sp, fig_dir, eff_lang, smooth, dpi, save_pdf),
            plot_group_comparison(
                rows,
                [
                    "B7",
                    "B7_MapRule",
                    "Gate54",
                    "Gate54_NoEKF_retrain",
                    "Gate54_NoMap_retrain",
                    "Gate54_HeightOnly_retrain",
                    "Gate54_BlockOnly_retrain",
                    "Gate54_MirrorOnly_retrain",
                ],
                sp,
                "ablations",
                f"{sp.upper()} 集 · 独立重训消融逐帧对比",
                f"{sp.upper()} Split · Independently Retrained Ablations (Per-Frame)",
                fig_dir,
                eff_lang,
                smooth,
                dpi,
                save_pdf,
            ),
        ):
            if p is not None:
                generated.append(p)

        # Stress test frame curves (merge B7 & Gate54 reference with stress_frames_<sp>.csv)
        stress_rows = read_csv_rows(run_dir / f"stress_frames_{sp}.csv")
        if stress_rows:
            ref_rows = [r for r in rows if r["method"] in ("B7", "Gate54")]
            p_stress = plot_group_comparison(
                ref_rows + stress_rows,
                ["B7", "Gate54", "EKFOff", "MapOff", "MapShift", "Always"],
                sp,
                "stress",
                f"{sp.upper()} 集 · 反事实压力测试逐帧对比",
                f"{sp.upper()} Split · Counterfactual Stress Tests (Per-Frame)",
                fig_dir,
                eff_lang,
                smooth,
                dpi,
                save_pdf,
            )
            if p_stress is not None:
                generated.append(p_stress)

        # Per-environment faceted frame curves
        env_rows = read_csv_rows(run_dir / f"env_frames_{sp}.csv")
        generated.extend(plot_by_environment(env_rows, sp, fig_dir, eff_lang, smooth, dpi, save_pdf))

        # Standalone per-metric figures
        generated.extend(
            plot_standalone_per_metric(rows, sp, fig_dir, eff_lang, smooth, dpi, save_pdf, requested_metrics=metrics)
        )

        # Equal-recall PR & GOSPA summary
        pr_rows = read_csv_rows(run_dir / f"pr_curve_{sp}.csv")
        p_pr = plot_equal_recall_pr(pr_rows, sp, fig_dir, eff_lang, dpi, save_pdf)
        if p_pr is not None:
            generated.append(p_pr)

    print(f"Generated {len(generated)} figures under {fig_dir}", flush=True)
    return generated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Plot per-frame multi-baseline, multi-metric line charts.")
    ap.add_argument("--dir", type=Path, help="Run output directory containing frames_<split>.csv.")
    ap.add_argument("--legacy-csv", type=Path, help="Optional legacy V11.5.3/V11.5.4 frames CSV (e.g. frames54.csv).")
    ap.add_argument("--out", type=Path, help="Output directory when using --legacy-csv.")
    ap.add_argument("--splits", default="", help="Comma-separated splits to plot (default: auto-detect all frames_*.csv).")
    ap.add_argument("--metrics", default="", help="Optional comma-separated metric list for standalone per-metric plots.")
    ap.add_argument("--smooth", type=int, default=1, help="Optional moving-average window (1 = exact raw per-frame curve).")
    ap.add_argument("--dpi", type=int, default=180)
    ap.add_argument("--pdf", action="store_true", help="Also save vector PDF alongside PNG.")
    ap.add_argument("--lang", choices=["auto", "zh", "en"], default="auto")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    metric_list = [m.strip() for m in args.metrics.split(",") if m.strip()] or None

    if args.legacy_csv is not None:
        if not args.legacy_csv.is_file():
            raise SystemExit(f"ERROR: legacy CSV not found: {args.legacy_csv}")
        eff_lang = setup_matplotlib(args.lang)
        rows = read_csv_rows(args.legacy_csv)
        if not rows:
            raise SystemExit(f"ERROR: legacy CSV is empty: {args.legacy_csv}")
        out_dir = (args.out or args.legacy_csv.parent / "figures_legacy").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        tags = sorted({r.get("tag", "legacy") for r in rows})
        for tag in tags:
            sub = [r for r in rows if r.get("tag", "legacy") == tag]
            plot_core_grid(sub, tag, out_dir, eff_lang, args.smooth, args.dpi, args.pdf)
            plot_all_baselines_overlay(sub, tag, out_dir, eff_lang, args.smooth, args.dpi, args.pdf)
            plot_standalone_per_metric(sub, tag, out_dir, eff_lang, args.smooth, args.dpi, args.pdf, requested_metrics=metric_list)
        print(f"Legacy plots saved under {out_dir}", flush=True)
        return

    if args.dir is None:
        raise SystemExit("ERROR: pass --dir <run_output_dir> or --legacy-csv <frames.csv>")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()] or None
    generate_all_plots(
        args.dir.resolve(),
        splits=splits,
        smooth=args.smooth,
        dpi=args.dpi,
        save_pdf=args.pdf,
        lang=args.lang,
        metrics=metric_list,
    )


if __name__ == "__main__":
    main()
