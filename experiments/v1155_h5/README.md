# V11.5.5：对齐原生成数据集（`v1131_if` HDF5）的全基线完整验证与逐帧可视化

> **完整运行手册（含版本选择、数据集生成与审计、`tmux` 后台启动命令、多种子稳定性与全部逐帧折线图说明）请直接阅读：[VALIDATION_RUNBOOK.md](./VALIDATION_RUNBOOK.md)**。

## 模块总览

| 文件 | 作用 |
| :--- | :--- |
| `VALIDATION_RUNBOOK.md` | 详细服务器运行手册（版本选择、数据集准备、`tmux` 命令、输出速查与排错） |
| `BASELINES_AND_DATA_SPEC.md` | 物理建模、`v1131_if` 数据集全字段明细与 16 条基线/消融 + 4 组压力测试逐条技术说明 |
| `h5_adapter.py` | 只读 `manifest.json` + HDF5 分片适配器，直读 `metadata['planes']`，按 `group_id` 零泄漏划分 `val_select / val_cal / val_dev` |
| `baselines_h5.py` | 对齐 12 维 HDF5 点云的全基线实现（`B1–B7` 统一 `front51`、`B7_MapRule`、`Mean`、`Gate53`、`Gate54`、5 组独立重训消融、4 组压力测试、多进程特征提取与断点权重加载） |
| `metrics_h5.py` | 流式 $O(N)$ 评测、利用 `labels[...,0]` 拆分鬼影/杂波误报、断轨/重识别/最长失跟时长、等召回 PR 曲线与序列级 Bootstrap 95% 置信区间 |
| `run_h5_validation.py` | 主控入口：支持 `--audit-only`（E1 审计）、`--workers N`（多进程并行）、`--ckpt-dir`（断点续评）与 `--plot` |
| `plot_h5_frames.py` | 独立多基线、多指标逐帧折线图可视化脚本（支持任意帧长、滑动平滑、矢量 PDF、单指标高清独立图与历史 CSV 兼容） |
| `aggregate_seeds.py` | 多种子（如 `54 / 55 / 56`）均值 ± 标准差自动汇总脚本 |
| `run_h5.sh` | 一键脚本（内置 `USE_TMUX=1` 自动挂 `tmux` 与日志落盘） |
| `test_h5_pipeline.py` | 基于 `v11/full1131.py` 同构微型 HDF5 的端到端自动化验证测试 |

## 快速启动（挂 `tmux`）

```bash
export WORK=/mnt/disk1/wangzihan/ghost_v11
export RADAR_DATA="$WORK/data/v1131_if"
export PY=/mnt/disk1/wangzihan/conda_envs/transrad_env/bin/python

# 1. E1 只读数据审计
USE_TMUX=1 STAGE=audit_data OUT_DIR="$WORK/runs/v1155_e1_audit" bash experiments/v1155_h5/run_h5.sh

# 2. 分层 200 条长序列快速验证 + 逐帧折线图
USE_TMUX=1 STAGE=audit200 WORKERS=16 DEVICE=cuda:0 OUT_DIR="$WORK/runs/v1155_audit200" bash experiments/v1155_h5/run_h5.sh

# 3. 全量 33,000 条正式验证 + 逐帧折线图
USE_TMUX=1 STAGE=full WORKERS=16 DEVICE=cuda:0 OUT_DIR="$WORK/runs/v1155_full" bash experiments/v1155_h5/run_h5.sh
```
