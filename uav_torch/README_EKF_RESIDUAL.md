# 原数据三方法对照：传统基线 + 重训 CNN + EKF 状态残差网络

本工程不改原场景、雷达生成、随机数、分片、标签或布局组划分。`baselines/traditional.py` 与原适配版逐字节一致；传统方法无需重新训练。CNN 使用原架构从头训练。新增 `EKFResidualNet` 以原传统方法在同一历史窗口的状态/分类输出为初值，最后一层严格零初始化，然后学习位置、速度和类别的增量。

## 1. 当前实验实际做什么

| 方法 | 输入 | 训练/初值 | 输出 |
|---|---|---|---|
| 传统 | 完整窗口 RD、候选点云、站位、微多普勒 | 原 DBSCAN+EKF+匈牙利，不训练 | 原指标＋墙钟时间 |
| CNN+单向 LSTM | 同一原数据窗口；IF 模式可用可观测 MD 缓存 | 从头训练 | 原指标＋墙钟时间 |
| 原 PG 感知基线 | 同一原数据窗口 | 原有权重可保留；需要时单独评价 | 原指标＋墙钟时间 |
| EKF 状态残差 | 完整窗口 EKF 初值＋最近 K 帧 RD、末帧候选/物理状态 | 从头训练，零残差起步；可加几何损失 | 原指标＋墙钟时间 |

新模型**训练**时预计算每个窗口的 EKF 初值，减少逐 epoch 重复跟踪；**在线评价**时重算 EKF，墙钟时间包含传统方法及新网络。现在的 EKF 仍是原基线的“每窗口重建”，不是持续轨迹 ID。无训练型门控或不确定性分支，不宣称满足实时性。

## 2. Windows 目录与环境

建议将压缩包解压到旧 `鬼影仿真\v9\uav_torch` 的旁边，例如 `鬼影仿真\v10_ekf\uav_torch`，不要覆盖原代码、权重或数据。在新 `uav_torch` 文件夹的资源管理器地址栏输入 `powershell`，回车。

```powershell
python -m pip install -r .\requirements.txt
python .\check_environment.py --device cuda --strict
python .\check_physics_compat.py
python .\smoke_ekf.py --device cuda
```

`--strict` 面向已确认的 PyTorch 2.7.0+cu128 环境。Windows 单 GPU 先用 `--workers 0` 跑通，再试 `2`。所有命令中的路径变量按下面设置：

```powershell
$Manifest = (Read-Host '粘贴原正式数据 manifest.json 完整路径').Trim('"')
Test-Path -LiteralPath $Manifest
python -c "import json,sys; m=json.load(open(sys.argv[1],encoding='utf-8')); c=m['config']; print('mode=',c['mode'],'micro=',c['micro_doppler'],'chirps=',c['n_chirps'],'dt=',c['dt'],'episodes=',len(m['episodes']))" "$Manifest"
```

`Test-Path` 必须为 `True`。下例统一 `window=16`、`stride=8`、`epochs=10`、`batch-size=4`、`seed=42`；如果你旧实验窗口不是 16，可选择旧长度并在**所有预计算、训练、评价命令中一致修改**。原数据不重生成。若 `mode=rd`，见第 8 节。

## 3. 首先做 2-step 小样本检查

正式缓存很大时，可先直接运行 `smoke_ekf.py` 生成内存 IF 小样本验证零残差和反向传播。然后决定是否做正式缓存。正式实验不要使用 `--steps-per-epoch`。

## 4. IF 数据：可选生成 CNN 微多普勒缓存

当 `mode=if`、`micro_doppler=true`、`chirps>=16`，训练多轮时可先预计算可观测逐帧谱；缓存会占磁盘，先确认剩余空间。该缓存不是原数据分片。CPU 构建便于一致性检查；GPU 建缓存时一致性检查也选 CUDA。

```powershell
python .\precompute_md.py --manifest "$Manifest" --out .\cache_md --device cpu --frames-per-batch 8
python .\check_preprocess_cache.py --manifest "$Manifest" --md-cache .\cache_md --split train --window 16 --stride 8 --samples 8 --device cpu --verify-source-hashes
python .\check_preprocess_cache.py --manifest "$Manifest" --md-cache .\cache_md --split val --window 16 --stride 8 --samples 8 --device cpu
```

如果缓存成本过高，跳过这步，CNN 和 EKF 预计算会在线提取微多普勒；运行命令中同时去掉 `--md-cache .\cache_md`。`--md-cache` 只能对 IF 数据使用。

## 5. 预计算完整窗口 EKF 初值

这一步会对原数据的每个可用窗口运行**未改动的传统基线**，仅保存位置、速度、类别分数、掩码和微多普勒概率。没有标签进入推理。生成可能需要较长时间；程序按 episode 保存，可在中断后用相同命令继续，原分片只读。

```powershell
python .\precompute_ekf.py --manifest "$Manifest" --out .\cache_ekf_w16_s8 --window 16 --stride 8 --device cpu --md-cache .\cache_md
python .\check_ekf_cache.py --manifest "$Manifest" --prior-cache .\cache_ekf_w16_s8 --window 16 --stride 8 --split train --samples 4 --device cpu
python .\check_ekf_cache.py --manifest "$Manifest" --prior-cache .\cache_ekf_w16_s8 --window 16 --stride 8 --split val --samples 4 --device cpu
```

若未生成 `cache_md`，第一条命令去掉 `--md-cache .\cache_md`。`check_ekf_cache.py` 比对新鲜传统推理与缓存，并验证新模型初始输出与 EKF 的位置、速度及分类分数严格相同。缓存与 `manifest`、传统代码哈希、窗口/步长、源文件大小和修改时间绑定；任何一项变动须重建独立新目录。

## 6. 重新训练 CNN 和新模型

第一轮用 `workers=0`，确认显存和数据读取；正式比较各组固定同样数据、窗口、步长、batch、seed 和 epochs，分别用新目录，顺序运行。

```powershell
python .\train_preprocessed.py --manifest "$Manifest" --model cnn --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 0 --device cuda --seed 42 --lr 3e-4 --md-cache .\cache_md --out .\runs\cnn_new
```

无 MD 缓存时去掉 `--md-cache`。新模型先跑**不加几何损失**的对照，再跑几何版，才能区分 EKF 残差结构与损失的作用：

```powershell
python .\train_ekf_residual.py --manifest "$Manifest" --prior-cache .\cache_ekf_w16_s8 --window 16 --stride 8 --history-frames 4 --epochs 10 --batch-size 4 --workers 0 --device cuda --seed 42 --lr 3e-4 --lambda-geo 0 --out .\runs\ekf_residual_supervised
python .\train_ekf_residual.py --manifest "$Manifest" --prior-cache .\cache_ekf_w16_s8 --window 16 --stride 8 --history-frames 4 --epochs 10 --batch-size 4 --workers 0 --device cuda --seed 42 --lr 3e-4 --geometry-mode full --lambda-geo 0.05 --out .\runs\ekf_residual_geo
```

`history-frames=4` 是新模型低开销设计；CNN 用完整 16 帧。比较精度时说明两者输入时序长度/模型计算不同，不能把所有差异归因于 EKF 残差或物理损失。`--lambda-geo` 只对真实直接路径候选施加训练约束；它不会增加推理计算。0.05 是验证集搜索起点。

新模型输出目录有 `initial_validation.json`、`training_log.json`、`last.pt`、`best_position.pt` 和 `wall_clock.json`。CNN 从头训练入口保存 `training_log.json`、`last.pt`、每轮数据快照和 `wall_clock.json`；CNN 不生成 `best_position.pt`。这两个入口**不提供中断断点续训**，并会拒绝覆盖已有 `last.pt`；每次运行指定新的 `--out`。建议先确认磁盘容量和完整训练时长。

## 7. 使用同一测试窗口统一评价三种方法

**先在 val 选择新模型使用哪个组和权重**；最后才运行 test。以下假设选定 `ekf_residual_geo\best_position.pt`。`evaluate_wall.py` 固定 batch=1、workers=0，同样 W/stride；新模型在线重算 EKF，不读取训练时的 prior cache。

```powershell
python .\evaluate_wall.py --manifest "$Manifest" --model traditional --split test --window 16 --stride 8 --device cuda --out .\runs\traditional_test.json
python .\evaluate_wall.py --manifest "$Manifest" --model cnn --checkpoint .\runs\cnn_new\last.pt --split test --window 16 --stride 8 --device cuda --out .\runs\cnn_test.json
python .\evaluate_wall.py --manifest "$Manifest" --model ekf_residual --checkpoint .\runs\ekf_residual_geo\best_position.pt --split test --window 16 --stride 8 --device cuda --out .\runs\ekf_residual_test.json
python .\compare_wall.py --reports .\runs\traditional_test.json .\runs\cnn_test.json .\runs\ekf_residual_test.json --out .\runs\three_method_comparison.csv
```

若已有与同一 `manifest`/窗口匹配的旧 PG 权重，可保留并加入四方法比较：

```powershell
python .\evaluate_wall.py --manifest "$Manifest" --model pg --checkpoint "旧PG权重完整路径" --split test --window 16 --stride 8 --device cuda --out .\runs\pg_test.json
python .\compare_wall.py --reports .\runs\traditional_test.json .\runs\cnn_test.json .\runs\pg_test.json .\runs\ekf_residual_test.json --out .\runs\four_method_comparison.csv
```

`three_method_comparison.csv` 包含原 Precision/Recall/F1、分类正确目标的位置/速度 RMSE、网格 F1/IoU，另外增加**所有真实候选的位置/速度 RMSE、墙钟秒数、窗口每秒、单窗口 p50/p95**。`wall_clock_seconds` 从迭代测试窗口开始，包括磁盘读取、H2D、微多普勒、模型和指标更新，不含模型加载。预计算缓存时间须从 `cache_ekf_w16_s8\prior_index.json` 的 `build_wall_seconds`、`cache_md` 建造计时另外列出；训练 `wall_clock.json` 不含缓存建造。

如果要做正式实时评估，应另测 ADC/FFT/候选生成/在线跟踪/输出的连续系统、p99、冷启动和帧到告警延迟。本脚本按离线窗口逐个评价；传统 EKF 每窗口重新初始化，仍没有持续轨迹 ID，不能报告 MOTA/IDF1 或已满足实时要求。

## 8. 旧快速 RD 数据如何运行

旧 `mode=rd` 不含合成旋翼微多普勒。**不执行 `precompute_md.py`，也不传 `--md-cache`**。`precompute_ekf.py` 仍可读原 RD 分片、生成无有效微多普勒的 EKF 先验。CNN 从头训练命令加 `--allow-no-micro`；这组要明确标为“无微多普勒消融”，不能据此验证旋翼谱判别贡献。新模型缓存和测试命令其余相同。

## 9. 数据与代码边界、已知限制

- 原六个生成核心文件及原传统基线与先前适配包逐字节相同；新增模块写入独立 `cache_md`、`cache_ekf_*` 和 `runs`。原 IF/PT/HDF5 分片及标签没有改写。
- 新网络训练读取完整窗口 EKF 缓存，但 RD 只读取末 4 帧；在线测试从完整窗口重算传统 EKF 后再运行网络。这样报告的训练加速和推理墙钟时间各有明确边界。
- 传统先验对有轨迹的候选进行滤波，对未匹配候选保留原量测位置和零速度；零初始化意味着新模型最初完全复现该先验，而非所有位置都有高质量 EKF 轨迹。
- 原满窗口 EKF 是按窗口重新初始化的传统基线，预计算只减少训练重复运行，不会自动使在线推理变快。新网络的速度残差无旧头固定的每轴 ±40 m/s 上限，但仍需在验证集审计真值范围与发散情况。
- 目前执行容器无可用 PyTorch/GPU。本交付完成静态语法与源码哈希检查；目标环境的数值、缓存一致性和 CUDA 性能需依上述命令验证。不要把尚未实测的加速或精度写成结果。
