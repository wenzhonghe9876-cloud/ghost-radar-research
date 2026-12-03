# 无人机数据预处理优化训练版

本目录是完整可运行工程，新增 `train_preprocessed.py`、`train_physics_preprocessed.py`、`dataset_fast.py`、`precompute_md.py`、`check_preprocess_cache.py`、`evaluate_fast.py`、`profile_preprocess.py`。原 `train.py`、三个基线、原数据生成模块、数据分片格式和 train/val/test 划分保留。

## 环境与数据

沿用已有 PyTorch 2.7.0+cu128 环境，安装 `requirements.txt` 中的其他依赖。数据使用已有 `manifest.json`，无需重生成。先运行 `python check_physics_compat.py` 检查原基线代码，再按实际数据模式选择入口。`--window` 必须与已有权重一致。

### PG 网络：直接减少每批预处理

```bash
python train_preprocessed.py --manifest data/manifest.json --model pg --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 2 --device cuda --out runs/pg_fast
```

PG 不使用微多普勒分支，新入口不做该 STFT；固定 manifest 的 Dataset/DataLoader/worker 跨 epoch 复用。每轮仍生成独立快照并核查 manifest 未变化。`--follow` 动态生成模式继续逐轮刷新，不能使用缓存。

### CNN+LSTM：可选离线微多普勒缓存

适用于原 IF 数据（启用微多普勒、至少 16 chirps）。先预计算**仅由观测构成**的逐帧谱、特征和有效掩码，存到独立目录：

```bash
python precompute_md.py --manifest data/manifest.json --out data_md_cache --device cpu --frames-per-batch 8
python check_preprocess_cache.py --manifest data/manifest.json --md-cache data_md_cache --split train --window 16 --stride 8 --samples 8 --verify-source-hashes
python check_preprocess_cache.py --manifest data/manifest.json --md-cache data_md_cache --split val --window 16 --stride 8 --samples 8
python train_preprocessed.py --manifest data/manifest.json --model cnn --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 2 --device cuda --md-cache data_md_cache --out runs/cnn_cached
```

CPU 构建的缓存与 CPU 在线变换比较最直接；CUDA 建缓存时使用相同设备检查并容许微小浮点差异。缓存索引记录配置、算法代码哈希、源文件 SHA-256、大小和修改时间。训练启动校验配置/算法以及源文件大小/时间；`--verify-source-hashes` 会读取全部源文件进行完整校验。源分片及标签没有被改写，缓存只包含可观测输入。新算法或源分片变更需重新运行 `precompute_md.py` 并复查。

缓存可能占大量磁盘；小数据或只训练一两轮时，建立缓存可能比节省的计算更耗时。先量取缓存体积与单轮时间，计算总时间是否回本。若不传 `--md-cache`，CNN 保持原在线特征计算。

### 从已有第 5 轮权重做物理微调

原第 5 轮 `last.pt` 仍可用作新阶段的初始化权重。PG 无需缓存；CNN 可以在相同 IF 数据上用上述缓存：

```bash
python train_physics_preprocessed.py --manifest data/manifest.json --init-checkpoint runs/pg/last.pt --model pg --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 2 --device cuda --lr 3e-5 --lambda-geo 0.05 --lambda-motion 0 --out runs/pg_geometry_fast
```

物理损失仅参与训练；`--geometry-mode full` 保留原公式，`--geometry-mode soft` 是较弱的笛卡尔位置代理惩罚。两者权重需要分别在验证集调整。CNN 命令可加 `--md-cache data_md_cache`，并将模型与 checkpoint 改为 `cnn`。如需运动项，设置 `--lambda-motion`；该项需要前一帧前向与可靠关联，会增加训练时间。

## 测速与判读

```bash
python profile_preprocess.py --manifest data/manifest.json --model cnn --window 16 --stride 8 --batch-size 4 --workers 2 --device cuda
python profile_preprocess.py --manifest data/manifest.json --model cnn --window 16 --stride 8 --batch-size 4 --workers 2 --device cuda --md-cache data_md_cache
```

分别记录缓存生成耗时、缓存大小、冷启动与预热后的每轮秒数、窗口/秒、验证指标。该脚本只测读取/传输和微多普勒特征，不测模型前反传。PG 也可用 `--model pg` 测数据读取。

DataLoader 复用会改变单卡 shuffle 的逐步随机顺序；数据和划分不变，旧 checkpoint 的模型结构兼容，但不能保证与旧训练逐 step 相同。固定 manifest 训练中途变化会直接报错。GPU 上模型计算可能仍占主要时间，缓存不保证整轮显著提速。

## 当前验证范围

已静态编译所有 Python 源文件；`check_physics_compat.py` 确认原训练、评价、数据生成核心文件与验证版一致；并对六个生成核心文件做字节哈希比较。本执行环境没有可用 PyTorch/GPU，未声称完成数值一致性、多进程或端到端加速实测。请在目标设备先用小样本执行上述缓存一致性检查，再开展正式训练。
