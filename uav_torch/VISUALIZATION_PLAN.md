# 无人机定位三基线：可视化修改方案与使用说明

本版在 PyTorch 2.7.0+cu128 适配版上增加只读评价、预测导出和绘图。完整包含训练曲线、混淆矩阵、基线指标对比、定位/鬼影抑制、微多普勒、轨迹/时序误差六类结果，并增加网格误差图和 RD 图。旧版数据、划分、三个模型、损失函数、训练入口和 checkpoint 均保留。

## 1. 改动范围

| 文件 | 职责 |
|---|---|
| `visualization_data.py` | 同一 DataLoader 批次依次交给三个模型；统计整体及分组指标、直方图；按帧保存 CPU tensor |
| `visualization_plots.py` | 离线读取指标/张量/训练日志，生成 PNG、矢量 PDF、CSV 和本地 HTML 图集 |
| `visualize.py` | `run` 评价＋导出＋绘图；`plot` 只重绘，无需重新推理 |
| `requirements-viz.txt` | 原 h5py 依赖加 matplotlib，不安装或替换 torch |
| `tests/test_visualization.py` | 条件误差、溢出、空样本及鬼影误报分母测试 |

本次不修改 `config.py`、`scene_torch.py`、`radar_torch.py`、`dataset_torch.py`、`tensor_utils.py`、`generate_torch.py`、三个模型、`train.py` 或 `evaluate.py`。上一版完成训练的适配模型权重可以直接使用；更早的旧架构权重仍然不兼容。

数据生成/训练/推理/指标累计继续使用 PyTorch tensor。仅最终绘图调用 `.cpu().tolist()`，由 matplotlib 在展示边界接收；没有把 NumPy 引入模型计算流程。JSON/CSV 是供人阅读的指标导出，不承担训练数据接口。

## 2. 六类可视化的具体输出

### 2.1 训练与验证：01_training

2×2 图：训练总 Loss、验证 F1、验证条件位置 RMSE、验证真目标网格 IoU，横轴均为 epoch。两条线分别是 CNN＋LSTM 和感知网络；传统基线不训练，不编造其 loss。只画日志中实际记录的 epoch，不平滑、不补点。原训练入口没有记录 validation loss，因此该图不声称展示验证损失。

### 2.2 分类混淆矩阵：02_confusion

三个模型并列。纵轴真值类别，横轴预测类别；背景、真实无人机、鬼影、杂波四类。每个格子显示计数和按行归一化比例。无该类样本的行写 N/A，不把“没样本”解释成 100% 正确。

这是检测到的候选点混淆矩阵，非整幅网格背景分类矩阵，因此背景行可能没有样本。

### 2.3 三基线指标对比：03_compare_*

优先使用折线，但为横轴保留可解释的顺序：

| 图 | 横轴 | 纵轴/展示规则 |
|---|---|---|
| `03_compare_level` | 实际存在的 S0—S4 | 六个独立面板：Precision、Recall、F1、位置 RMSE、速度 RMSE、网格 IoU |
| `03_compare_num_bs` | 实际存在的基站数量 | 每个面板三条基线曲线 |
| `03_compare_num_targets` | 实际存在的目标数量 | 每个面板三条基线曲线 |
| `03_compare_pr_cdf` 左图 | Recall | Precision：按 true 类输出分数扫描阈值 |
| `03_compare_pr_cdf` 右图 | 三维定位误差（m，对数横轴） | 条件误差分布的累计比例 |

固定配色：传统蓝色圆点、CNN 橙色方点、感知网络紫色三角点。不同指标分面，不把 F1、米、米/秒接在同一条折线上。只有一个条件时只显示点；没有样本的条件不补零，不伪造 S0—S4 全覆盖。若某条件没有正确识别的真实候选，其 RMSE 保留缺失，折线断开。

分组先累计 TP/FP/FN、误差平方和与样本数，再计算指标，而非把不同样本量的 episode 指标直接平均。`metrics.csv` 附分组窗口数和布局数，以及 ghost_false_accept_rate（鬼影被判成真目标的比例）。

**解读边界：**原场景等级同时改变墙面、SNR、基站数和目标数等因素。因此默认分组曲线是当前数据集的描述性对比，不能据此声称“只有基站数导致了变化”。要研究单因素效应，应另设受控实验，本版不为画线而改动既有数据或重新划分。S 等级是有序类别，不在相邻等级间做连续插值。

PR 采用 0.01 分数直方图近似，true-vs-rest 阈值决策与四分类 argmax 决策不完全等价。测试集曲线仅报告，不用来选择部署阈值。CDF 以 0.1 m 分箱，≥100 m 单独计入溢出数和总分母；不会把大误差删掉以抬高 CDF。

### 2.4 定位与鬼影抑制：04_localization、04_grid

相同 episode、帧和基站的四幅并列图：真值、传统、CNN、感知网络。定位图使用统一 300×300 m 平面坐标，基站用三角形；正确真目标绿色，误报为目标的候选红色，漏判的真实候选用橙色空心符号。

网格图严格复用当前评价的 2 m 网格规则：绿=TP，红=FP，橙=FN；为便于观察，加空心轮廓强调占用格子，不插值、不改变网格分辨率。

这是单站候选视图，不能把候选 FN 等同于“所有物理目标的漏检”。地图外位置会被坐标范围裁剪，数值评价仍按原规则处理。

### 2.5 RD 与微多普勒：05_rd_micro

一幅 RD 幅度热图（相对当前图峰值，−60—0 dB）和真实目标/鬼影各一幅微多普勒谱。频率轴为消除测得主体速度后的 Doppler，时间轴为近似 CPI 内时间。谱由原来保存的复 RD 距离门反推并 STFT、归一化和重采样；不是原始全阵列 IQ，也不宣称精确 RPM。

展示样本只在当前帧可观测候选中，分别挑选 SNR 最高的真实/鬼影实例。真值仅用于事后选图，模型推理不读取标签。若某类没有可用谱，则标注缺失，不拿其他帧冒充。谱标题附三个模型的 `P(class=true)`，它是分类分数而非已校准微多普勒概率；鬼影可能保留旋翼特征。

### 2.6 轨迹与时序：06_trajectories、06_time_errors

输出 XY/三维位置序列，以及位置 RMSE/Recall 随时间折线。只连接实际导出的当前帧输出，缺失预测用 NaN 断线。

**重要定义：**当前三个模型并未共同输出连续 track ID。轨迹图是在评价后利用真值目标 ID，归组“正确识别的直接路径候选”，对各站预测位置求均值，以检查定位序列。该图必须称为“真值对应的定位诊断轨迹”，不能作为无真值辅助的在线跟踪结果，也不能据此报告 MOTA/IDF1。时序 RMSE 使用融合前候选点误差，与整体条件 RMSE 定义一致。

## 3. 一条命令生成全部图

保留你当前 PyTorch 2.7.0+cu128 环境：

```bash
cd uav_torch
python -m pip install -r requirements-viz.txt
```

在两个网络训练完后，运行以下一行。window 必须与两个 checkpoint 一致，manifest 使用同一测试数据；传统模型不需要权重：

```bash
python visualize.py run --manifest data/full_if/manifest.json --cnn-checkpoint runs/cnn/last.pt --pg-checkpoint runs/pg/last.pt --cnn-log runs/cnn/training_log.json --pg-log runs/pg/training_log.json --window 16 --stride 8 --device cuda --workers 4 --batch-size 2 --export-frames 128 --out results/visualization_01
```

完成后打开 `results/visualization_01/figures/index.html`，查看全部图。每幅图同时保存 PNG 和 PDF。

输出目录还包括：

- `comparison.json`：整体/分组指标、阈值与误差直方图、模型权重哈希、测试样本哈希、条件样本量。
- `frames/*.pt`：所选 episode 的限量逐帧张量，包括当前帧共享观测、微多普勒谱、真值及三个方法预测。
- `figures/metrics.csv`：可直接用于论文结果表的原始指标与样本量。

默认选择 split 中第一个有足够帧的 episode，最多保存前 128 个当前帧输出。`--episode 123` 指定序列；`--export-frames 512` 增加保留帧数。导出受限不减少整体指标统计；`--max-batches` 才会截断评价，并在报告中标明 partial。原文件不会静默覆盖，每次 run 使用新的 `--out`。

对轨迹图需要更密集的时间采样时，使用 `--stride 1`；这只改变评价窗口采样密度，不改数据划分或训练权重。全部三个基线必须使用相同 stride。

## 4. 只更换展示帧/基站，不重复模型推理

```bash
python visualize.py plot --report results/visualization_01/comparison.json --cnn-log runs/cnn/training_log.json --pg-log runs/pg/training_log.json --station 1 --frame-index 10
```

`frame-index` 是已导出帧列表的从零开始下标，不是绝对 frame_id。plot 会覆盖同一 figures 目录里的图片；不改预测张量、模型或数据。

## 5. 用包内 IF 小数据调通

原样例只有 S1，一种基站/目标数量，因此分组对比只能显示一个条件的点；这不是绘图错误。先训练两个小模型：

```bash
python train.py --manifest examples/if_demo/manifest.json --model cnn --window 4 --stride 1 --epochs 4 --batch-size 2 --workers 0 --device cuda --out runs/viz_cnn
python train.py --manifest examples/if_demo/manifest.json --model pg --window 4 --stride 1 --epochs 4 --batch-size 2 --workers 0 --device cuda --out runs/viz_pg
python visualize.py run --manifest examples/if_demo/manifest.json --cnn-checkpoint runs/viz_cnn/last.pt --pg-checkpoint runs/viz_pg/last.pt --cnn-log runs/viz_cnn/training_log.json --pg-log runs/viz_pg/training_log.json --window 4 --stride 1 --device cuda --workers 0 --export-frames 16 --tag "SMOKE TEST - NOT A BENCHMARK" --out results/viz_smoke
```

只有短程训练时，网络可能没有正确识别的真目标；图中 RMSE/CDF/估计轨迹缺失是正确反映结果，不能填零或用真值替代。短程测试图不用于判断哪个基线更好。

## 6. 大规模/GPU/多卡约定

- 现有多进程生成、多卡生成及训练保持不变；本版可视化 runner 是单进程单设备的只读评价入口，可通过 `--device cuda:1` 选择卡。
- 可视化 runner 不用 torchrun 启动多个写入同一目录的进程；若要多 GPU 同时画不同实验，分别传不同设备、输出目录。
- 主进程在 GPU 推理与计算微多普勒，DataLoader CPU 工人读取 HDF5/PT。matplotlib 在 CPU 离线渲染，不放在训练反向传播路径。
- 整体指标和 PR/CDF 只保留定长累加器；逐帧 PT 有明确数量上限。重绘只保留所选帧完整 RD，其余帧只保留轨迹诊断字段，避免把所有 RD 再堆入内存。
- 三模型读取同一批 tensor，记录同一 `(episode_id, frame_id)` 哈希。检查两个 checkpoint 的版本、模型名、config_hash、window；训练数据快照或 epoch 不一致会写入警告。超参数、训练步数与随机种子的研究公平性仍需实验者保持一致。
- 分组区间置信带尚未实现；不把单次运行的线当成多种子均值。论文级统计应另行按独立布局/随机种子重复实验，不对重叠窗口做独立样本假设。
