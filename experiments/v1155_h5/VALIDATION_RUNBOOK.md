# 大论文全基线验证与数据集运行指南（V11.5.5 · 对齐原 `v1131_if` 数据集 · `tmux` 后台运行版）

本文档明确说明：**使用哪一版代码分支**、**使用哪一版数据集**、**如何生成或审计数据集**、**如何在服务器上挂 `tmux` 跑通全部基线验证（从 200 条快速核验到 33,000 条全量与 3 种子稳定性）**，以及**如何输出全部逐帧折线图**。

---

## 一、版本选择结论（先看这里，避免混用版本）

### 1. 代码版本选择

> **正式验证统一使用分支：`experiment/v1155-h5-full-validation`，运行入口位于 `experiments/v1155_h5/`。**

仓库各分支定位与边界对照表：

| 分支名称 | 对应阶段 | 用途与现状 | 本轮正式验证是否使用 |
| :--- | :--- | :--- | :--- |
| **`experiment/v1155-h5-full-validation`** | **V11.5.5（最新）** | **完整对齐原 `v1131_if` 33,000×200 帧 HDF5 数据集**：覆盖全部 16 个基线/规则/独立重训消融 + 4 组压力测试 + 多进程并行 + 断点续评 + E1 数据审计 + 多种子汇总 + 全指标逐帧折线图 + 内置 `tmux` 启动 | **✅ 正式验证唯一主入口** |
| `experiment/v1154-mirror-gate` | V11.5.4 | 导师汇报小样本自生成 `.pkl`（48/64 帧）复核版；不含 HDF5 加载器、直连 12 维点云会报错 | 仅作历史小样本复现参照，不跑全量 |
| `experiment/v1153-baselines` | V11.5.3 | B1–B7 + Gate53 小样本自生成 `.pkl` 复核版 | 仅作历史参照 |
| `v1141-thesis` | V11.4.1 | `v11/full1131.py` 数据生成器 + `uav_torch/check114.py` 只读绑定与单窗口 `--smoke` | 仅在**重新生成数据集**时使用其 `v11/full1131.py`（本分支已完整继承） |
| `v11-rebuild` | V11.3 | 旧版生成器，无 RD FP32 溢出回退 | ❌ 已由 V11.3.1 替代 |
| `main` | 早期 V10 | 早期初始源码（默认含微多普勒开关） | ❌ 不用于本轮大论文验证 |

### 2. 数据集版本选择

> **正式验证统一使用服务器上已生成并核验通过的 V11.3.1 完整数据集（`v1131_if`）。**

- **默认服务器路径**：`/mnt/disk1/wangzihan/ghost_v11/data/v1131_if`（通过环境变量 `RADAR_DATA` 指向）
- **版本特征**：
  - 由 `v11/full1131.py` 生成，**关闭微多普勒**（仅保留目标整体运动普通多普勒），开启 **RD 幅值 > 65504 自动回退 FP32**（零 NaN/Inf）；
  - 规模：**33,000 条 × 200 帧**（20 Hz），严格按 `group_id` 划分 `train 21000 / val 4500 / test 4500 / ood 3000`；
  - 覆盖 3/5/8 基站、1/2/3/5/8 目标、5 种轨迹、5 类环境（`direct / ground / wall / building / mixed`）；
  - 根目录含完整 `manifest.json`（`complete: true`）与分片 `episodes/XXX/XXXXXX.h5`，每个 `.h5` 内含 12 维 `point_cloud`、`point_mask`、`bs_positions`、`truth_state`、`target_mask`、`labels`（直达=1/鬼影=2/杂波=3）、`rd_data` 及 `attrs['metadata']['planes']` 反射面几何。
- **严禁覆盖**：`v1131_if` 全程只读挂载/读取，**所有训练权重、CSV 结果、日志与图表必须写入独立的 `OUT_DIR`**（例如 `/mnt/disk1/wangzihan/ghost_v11/runs/v1155_*`）。

---

## 二、服务器环境准备与分支检出

### 1. 检查 Python 环境、GPU 与 `tmux`

```bash
export WORK=/mnt/disk1/wangzihan/ghost_v11
export RADAR_DATA="$WORK/data/v1131_if"
export PY=/mnt/disk1/wangzihan/conda_envs/transrad_env/bin/python

# 检查关键依赖和 tmux
which tmux
"$PY" -c "import torch, numpy, scipy, h5py, matplotlib; print('OK', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

若需要新建独立虚拟环境，安装依赖：

```bash
pip install torch numpy scipy h5py matplotlib
```

### 2. 创建独立 `git worktree` 检出最新验证分支（不影响原有目录）

```bash
cd "$WORK/code/radar"
git fetch origin experiment/v1155-h5-full-validation

# 如此前已有同名旧 worktree，可先查看 git worktree list
git worktree add --detach "$WORK/code/radar1155" origin/experiment/v1155-h5-full-validation
cd "$WORK/code/radar1155"
git log -n 2 --oneline
```

---

## 三、数据集怎么准备与核验（如已有 `v1131_if`，直接跳到第 2 步）

### 1. 仅当服务器尚未生成 `v1131_if` 时：挂 `tmux` 生成数据集

> ⚠️ 若 `$WORK/data/v1131_if/manifest.json` 已存在且 `complete: true`，**绝对不要重跑生成器**，直接跳过本步！

若需要从零或另建目录生成（以 `v1131_new_if` 为例，保留原数据不动）：

```bash
tmux new-session -d -s gen_v1131 "bash -lc '
  cd /mnt/disk1/wangzihan/ghost_v11/code/radar1155
  PY=/mnt/disk1/wangzihan/conda_envs/transrad_env/bin/python
  OUT=/mnt/disk1/wangzihan/ghost_v11/data/v1131_if
  # 先跑 check 冒烟与 30 条估算磁盘
  \"\$PY\" v11/full1131.py --out \"\${OUT}_check\" --device cuda:0 --stage check --mode if
  # 正式全量生成（支持断点续跑，预留 500 GiB 磁盘保护）
  \"\$PY\" v11/full1131.py --out \"\$OUT\" --device cuda:0 --stage full --mode if --chunk 8 --reserve-gib 500 \
    2>&1 | tee -a /mnt/disk1/wangzihan/ghost_v11/runs/gen_v1131.log
  exec bash
'"
tmux attach -t gen_v1131
```

### 2. E1 只读数据审计（必跑，约 1–3 分钟，挂 `tmux`）

检查 `manifest.json`、`config_hash`、零 `group_id` 跨集泄漏（含 `val_select / val_cal / val_dev` 三子集零重叠）、点云维度、`rd_data` FP16/FP32 回退统计、反射面元数据可得性与直达/鬼影/杂波标签统计：

```bash
cd "$WORK/code/radar1155"

USE_TMUX=1 TMUX_SESSION=v1155_audit_data \
PY="$PY" RADAR_DATA="$RADAR_DATA" \
OUT_DIR="$WORK/runs/v1155_e1_audit" \
STAGE=audit_data AUDIT_SAMPLE=300 \
bash experiments/v1155_h5/run_h5.sh
```

查看审计结果：
- 进度与日志：`tail -f "$WORK/runs/v1155_e1_audit/tmux_audit_data.log"`
- 审计报告：`cat "$WORK/runs/v1155_e1_audit/dataset_audit.json"`
- 确认 `group_overlaps: {}`、`corrupted_episodes: []`、`missing_planes_count: 0` 后，进入下一阶段。

---

## 四、端到端自检与分阶段全基线验证（全部挂 `tmux`）

### 阶段 0：10 秒本地/服务器全链路冒烟测试（不碰真实数据）

验证代码环境、12 维 HDF5 对齐、多进程并行、零真值泄漏、断点续评与 50+ 张逐帧折线图渲染：

```bash
cd "$WORK/code/radar1155"
"$PY" experiments/v1155_h5/test_h5_pipeline.py
```

看到 `PASS: full end-to-end HDF5 pipeline ... verified!` 即表示环境与代码 100% 就绪。

---

### 阶段 A（首选第一步）：分层 200 条长序列（200 帧）全基线核验（挂 `tmux`）

严格按 `导师汇报_V1154.html` §22 建议，先用分层 200 条 × 200 帧跑通全部 16 个基线/消融 + 4 组压力测试 + 延迟测试 + 逐帧折线图，核对指标趋势、耗时与内存：

```bash
cd "$WORK/code/radar1155"

USE_TMUX=1 TMUX_SESSION=v1155_audit200 \
PY="$PY" RADAR_DATA="$RADAR_DATA" \
OUT_DIR="$WORK/runs/v1155_audit200" \
STAGE=audit200 WORKERS=16 DEVICE=cuda:0 SEED=54 \
bash experiments/v1155_h5/run_h5.sh
```

> 说明：`WORKERS=16` 根据服务器物理 CPU 核数调整（推荐设为 CPU 核数的 50%–75%，如 8 / 16 / 24）；每个 worker 内部已强制 `torch.set_num_threads(1)` 与单线程 BLAS，避免线程争抢。

---

### 阶段 B：全量 33,000 条 × 200 帧正式验证（挂 `tmux`）

阶段 A 核验无误后，启动全量数据集正式训练与冻结评估（`train=21000 / val=4500 [自动按 group_id 拆为 val_select 50% / val_cal 35% / val_dev 15%] / test=4500 / ood=3000`）：

```bash
cd "$WORK/code/radar1155"

USE_TMUX=1 TMUX_SESSION=v1155_full_s54 \
PY="$PY" RADAR_DATA="$RADAR_DATA" \
OUT_DIR="$WORK/runs/v1155_full_seed54" \
STAGE=full WORKERS=16 DEVICE=cuda:0 SEED=54 \
bash experiments/v1155_h5/run_h5.sh
```

---

### 阶段 C：3 随机种子稳定性验证与自动均值±标准差汇总（挂 `tmux`）

按 `导师汇报_V1154.html` §22「设置 3 个训练种子作为初步稳定性检查」要求，一键串行跑完 `seed 54 / 55 / 56` 并自动产出 `multiseed_summary/` 汇总表：

```bash
cd "$WORK/code/radar1155"

# 对分层 200 条做 3 种子验证：把 STAGE_BASE 设为 audit200
# 对全量 33,000 条做 3 种子验证：把 STAGE_BASE 设为 full
USE_TMUX=1 TMUX_SESSION=v1155_multiseed \
PY="$PY" RADAR_DATA="$RADAR_DATA" \
OUT_DIR="$WORK/runs/v1155_multiseed_full" \
STAGE=multiseed STAGE_BASE=full SEEDS="54 55 56" \
WORKERS=16 DEVICE=cuda:0 \
bash experiments/v1155_h5/run_h5.sh
```

---

### 阶段 D：断点续评 / 复用冻结权重（不重新训练）

若训练权重已经保存在 `$WORK/runs/v1155_full_seed54/checkpoints/`，只需加测 `val_dev`、重跑 stress/latency 或调整 bootstrap 次数，传入 `CKPT_DIR` 即可跳过全部训练：

```bash
USE_TMUX=1 TMUX_SESSION=v1155_reeval \
PY="$PY" RADAR_DATA="$RADAR_DATA" \
OUT_DIR="$WORK/runs/v1155_full_seed54_reeval" \
CKPT_DIR="$WORK/runs/v1155_full_seed54" \
STAGE=full SPLITS="val_dev,test,ood" WORKERS=16 \
bash experiments/v1155_h5/run_h5.sh
```

---

## 五、逐帧折线图可视化脚本用法与产出清单

运行 `run_h5.sh` 结束时会自动调用 `plot_h5_frames.py` 出图。也可以随时单独重绘（例如调整滑动平滑窗口、导出矢量 PDF 或挑选特定指标）：

```bash
# 1. 重绘指定运行目录的全部逐帧折线图（PNG + 矢量 PDF）
"$PY" experiments/v1155_h5/plot_h5_frames.py \
  --dir "$WORK/runs/v1155_full_seed54" \
  --splits test,ood \
  --smooth 1 --dpi 200 --pdf

# 2. 长序列（200 帧）带 5 帧滑动平均曲线（保留原始浅色折线 + 实线平滑趋势）
"$PY" experiments/v1155_h5/plot_h5_frames.py \
  --dir "$WORK/runs/v1155_full_seed54" \
  --splits test,ood \
  --smooth 5 --dpi 200

# 3. 仅导出指定单指标独立高清逐帧图
"$PY" experiments/v1155_h5/plot_h5_frames.py \
  --dir "$WORK/runs/v1155_full_seed54" \
  --metrics RMSE,rms_gospa,F1,recall,fp_ghost_per_frame
```

### 输出目录结构速查

| 文件 / 目录 | 内容说明 |
| :--- | :--- |
| `run_metadata.json` | 本次运行完整溯源（Git commit、`config_hash`、各 split 样本数、选定阈值与总耗时） |
| `choice_h5.json` / `tune_dev.csv` / `tune_map_rule_dev.csv` | `val_dev` 上选出的 `Gate54(alpha, cut)` 与 `B7_MapRule(mirror_cut)` 扫描记录 |
| `checkpoints/*.pt` | 冻结权重（`b7_mix.pt`, `B3.pt`–`B6.pt`, `gate53.pt`, `gate54_alpha*.pt`, 5 组独立重训消融） |
| `scores_<split>.csv` | 全部 16 个基线/消融总表（RMSE、RMS GOSPA 及三项分量、F1/P/R、鬼影/杂波误报、断轨/换 ID/失跟/恢复、jerk、EKF 占比） |
| `frames_<split>.csv` | **全部基线 × 全部指标逐帧明细表（`t = 0 .. 199`）** |
| `env_<split>.csv` & `env_frames_<split>.csv` | 五类环境（`direct / ground / wall / building / mixed`）汇总与逐帧表 |
| `stratum_<split>.csv` | 难例矩阵：`(environment, bs ∈ {3,5,8}, targets ∈ {1,2,3,5,8})` 分层指标表 |
| `pairs_<split>.csv` & `intervals_<split>.csv` | 共同目标配对 RMSE 差值与序列级配对 Bootstrap 95% 置信区间 |
| `pr_curve_<split>.csv` | `B7`、`B7_MapRule`、`Gate54`、`NoEKF`、`NoMap` 等召回 PR 扫描表 |
| `stress_<split>.csv` & `stress_frames_<split>.csv` | `EKFOff / MapOff / MapShift / Always` 反事实压力测试总表与逐帧表 |
| `latency_<split>.csv` | 真实 `batch=1` 逐帧墙钟时延（P50 / P95 / P99 / 超 50 ms 帧数与比例） |
| `figures/frames_<split>_core_grid.png` | 三组基线（`B1–B3 \| B4–B6 \| B7/MapRule/Gate53/Gate54`）× 6 核心指标逐帧网格图 |
| `figures/frames_<split>_all_baselines_overlay.png` | 全部基线同图 6 指标逐帧折线总览 |
| `figures/frames_<split>_gospa_fp_decomp.png` | GOSPA `loc²/miss²/false²` 与 `FP_ghost/FP_clutter/FN` 逐帧拆解图 |
| `figures/frames_<split>_ablations.png` | `B7`、`B7_MapRule`、`Gate54` 及 5 组独立重训消融逐帧折线图 |
| `figures/frames_<split>_stress.png` | 4 组反事实压力测试逐帧折线图 |
| `figures/frames_<split>_by_env_<metric>.png` | 五类环境分面逐帧折线图 |
| `figures/per_metric/<split>_<metric>_frames.png` | 每个指标单独一张高清逐帧图（可直接插入论文/PPT） |
| `figures/summary_<split>_equal_recall_pr.png` | 等召回 Precision–Recall 与 Recall–RMS GOSPA 折中曲线 |

---

## 六、`tmux` 后台管理速查

```bash
tmux ls                            # 查看所有正在运行的后台会话
tmux attach -t v1155_full_s54      # 进入指定会话查看实时进度
# 在会话内按 Ctrl+b 然后松开再按 d  -> 安全分离会话（程序继续在后台跑）
# 在会话内按 Ctrl+b 然后按 [        -> 进入滚屏模式（方向键/PgUp 翻看历史，按 q 退出）
tail -f "$OUT_DIR/tmux_full.log"   # 不进入 tmux 直接实时盯日志
tmux kill-session -t v1155_full_s54 # 仅在需要强制终止任务时执行
```

---

## 七、实验严谨性与防泄漏红线

1. **严禁拿 `test` 或 `ood` 调参**：所有阈值（`alpha`、`cut`、`mirror_cut`）仅允许在 `val_dev` 上选定；若依据 `test` 改动模型，必须记录并冻结新版本。
2. **新旧口径分开报告**：本套全量 200 帧结果与历史 V11.5.3 / V11.5.4 小样本（48/64 帧自生成 `.pkl`）结果属于不同数据规模与统一前端（`front51`），论文中必须分别标注，不得直接跨口径相减。
3. **负结果原样保留**：若全量验证中 `Gate54_NoEKF_retrain` 或 `B7_MapRule` 在某指标上优于或持平完整 `Gate54`，须如实记录并按 `导师汇报_V1154.html` §22 的停机标准收敛论文贡献表述。
