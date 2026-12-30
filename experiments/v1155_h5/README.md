# V11.5.5：对齐原生成数据集（`v1131_if` HDF5）的全基线完整验证与逐帧可视化

本目录在完整保留 `experiments/v1153/` 历史脚本的前提下，补齐了 **V11.5.4 大论文全基线** 与 **原生成 33,000 条 × 200 帧 HDF5 数据集（`v11/full1131.py` / `manifest.json`）** 之间的全部接口缺口，并提供独立的**多基线、多指标逐帧折线图可视化脚本**。

## 解决的接口断层

1. **只读 HDF5 适配器（`h5_adapter.py`）**：复用 `uav_torch/check114.py:bind` 校验 `manifest.json`、`config_hash`、分片完整性与 `group_id` 零跨集泄漏；将 `val` 按 `group_id` 严格划分为互不重叠的 `val_select / val_cal / val_dev`，`test / ood` 锁定仅用于最终盲测。
2. **12 维点云安全兼容（`baselines_h5.py:prepare_ekf_frame`）**：修复原 `reference50.py` 与 `gate54.py` 对 12 维 HDF5 `point_cloud` 执行 `F.pad(..., (0,5))` 导致 17 维崩溃的 Bug；支持 `--std-mode fixed`（严格对齐 V11.5.4 固定 $R$ 口径）与 `--std-mode native`（使用 HDF5 自带仿真标准差）。
3. **直接读取 HDF5 内置反射面地图（`h5_adapter.py:parse_planes_from_metadata`）**：直接从 `h.attrs['metadata']['planes']` 读取 `(plane_p, plane_n, plane_u, plane_v, plane_extent)`，不再重跑 `Flight(j)`，避免源码漂移和重复仿真开销。
4. **统一 B7 训练/推理前端**：默认在训练与推理两端统一使用拆分版 `front51.Tracker`（修复历史 `front50` 训练 / `front51` 推理不一致问题），亦保留 `--frontend front50` 对照开关。
5. **流式内存受控与评价升级（`metrics_h5.py`）**：消除 `sum(L, [])` 的 $O(N^2)$ 拼接瓶颈与整批 pickle OOM；利用原 HDF5 `labels[..., 0]` 拆分 **鬼影误报（`FP_ghost`）** 与 **杂波误报（`FP_clutter`）**；新增 **等召回 PR 曲线**、**断轨次数 / 跨遮挡换 ID / 最长失跟时长 / 恢复耗时**，以及 **独立重训版消融**（`NoEKF`、`NoMap`、`HeightOnly`、`BlockOnly`、`MirrorOnly`）与反事实压力测试（`EKFOff`、`MapOff`、`MapShift`、`Always`）。
6. **多基线多指标逐帧折线图脚本（`plot_h5_frames.py`）**：不硬编码 48/64 帧，原生支持 200 帧长序列及任意帧数，自动生成总览网格图、全基线同图叠加折线图、GOSPA 与鬼影/杂波误报逐帧分解图、独立重训消融逐帧图、反事实压力测试逐帧图、五类环境分面逐帧图、单指标高清独立逐帧图以及等召回 PR 曲线。

## 服务器运行示例

```bash
export WORK=/mnt/disk1/wangzihan/ghost_v11
export RADAR_DATA="$WORK/data/v1131_if"
export PY=/mnt/disk1/wangzihan/conda_envs/transrad_env/bin/python

# 1. 第一阶段：分层 200 条长序列（200 帧）快速核验（推荐先跑）
STAGE=audit200 OUT_DIR="$WORK/runs/v1155_audit200" DEVICE=cuda:0 \
  bash experiments/v1155_h5/run_h5.sh

# 2. 第二阶段：全量 33,000 条数据集正式验证
STAGE=full OUT_DIR="$WORK/runs/v1155_full" DEVICE=cuda:0 \
  bash experiments/v1155_h5/run_h5.sh
```

## 单独重绘逐帧折线图

```bash
# 对任意运行输出目录重新出图（支持平滑窗口与矢量 PDF）
python3 experiments/v1155_h5/plot_h5_frames.py \
  --dir "$WORK/runs/v1155_full" \
  --splits test,ood \
  --smooth 1 --dpi 200 --pdf

# 亦兼容重绘历史 V11.5.4 小样本 frames54.csv
python3 experiments/v1155_h5/plot_h5_frames.py \
  --legacy-csv experiments/v1153/frames54.csv \
  --out ./legacy_figs
```

## 端到端自动化单元测试

```bash
python3 experiments/v1155_h5/test_h5_pipeline.py
```

该测试会调用 `v11/full1131.py` 在临时目录构造与真实服务器完全同构的 20 条 HDF5 分片和 `manifest.json`，完整跑通只读绑定、零真值泄漏检查、全部 15 个基线/消融模型训练与冻结评估、反事实压力测试、实时性计时以及所有逐帧折线图渲染。
