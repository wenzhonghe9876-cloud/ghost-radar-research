# Ghost Radar Target Identification & Localization

低空多无人机雷达多径鬼影识别、定位与跟踪研究代码。当前仓库以 **2026-12-03 项目交接包** 为基线，包含 CNN/PG/传统算法、EKF 先验与残差原型、物理预处理训练入口及定位损失权重调度代码。

> **证据边界（请先读）**：V10 三基线图仅提供了历史观察；CNN/PG 条件定位 RMSE 约 2.8 m、2 m 网格 IoU 约 0.12 是图上近似读数，尚待正式 `metrics.csv` 核验。EKFResidualNet 尚无可用于证明定位提升的 V10 实验曲线。`loss_weight_policy.py` 的动态调度尚未在正式 V10 manifest、继承 checkpoint 和目标 GPU 上完成端到端训练。演示数据与演示日志不能替代正式实验。

## Repository layout

- `PROJECT_HANDOFF.md`：项目状态、证据边界与接续顺序。
- `DYNAMIC_WEIGHT_RUNBOOK.md`：定位权重实验操作手册。
- `NEW_CHAT_START.md`：项目新对话接续提示。
- `uav_torch/`：训练、评价、数据集、传统基线与网络源码。
- `docs/EXPERIMENT_ROADMAP.md`：下一阶段实验设计与判定规则。
- `docs/LITERATURE.md`：关键论文及官方/出版方链接。
- `.vscode/`：VS Code 工作区建议。

## Quick start

```bash
cd uav_torch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python check_environment.py
python -m pytest tests -q
```

GPU/CUDA PyTorch installation should follow the official PyTorch selector for the target machine. Do not assume the CPU environment used for handoff is the final training environment.

## Data and checkpoints

Do not commit private/raw radar data, formal V10 manifests, checkpoints, cached tensors, experiment output directories, or credentials. Put data and checkpoints outside the repository and pass explicit paths to scripts. Example manifests under `uav_torch/examples/` are synthetic/demo assets only.

## Experiment principles

1. Preserve episode-level train/validation/test split and the exact V10 preprocessing/window/stride protocol.
2. Compare B0, A0 (position weight 1), A1 (position weight 2), and D (epoch-boundary feedback) from the same inherited CNN checkpoint.
3. Use the same validation and checkpoint selection guard for every trainable arm. Select on validation only; test once.
4. Report all-true-candidate position RMSE, conditional RMSE, Recall, F1, 2 m occupancy IoU, velocity RMSE, training/inference wall time, and cache construction time.
5. Analyze traditional-algorithm anomaly review separately. Keep EKF/point-cloud localization fixed while measuring CNN classification net corrections and end-to-end latency.

See `docs/EXPERIMENT_ROADMAP.md` before launching formal runs.
