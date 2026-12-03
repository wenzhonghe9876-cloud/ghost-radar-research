# 可视化增补版

本版已加入六类可视化及统一三基线对比，优先使用按条件变化的折线图。先阅读 [VISUALIZATION_PLAN.md](VISUALIZATION_PLAN.md)，完整命令、指标定义、输出文件和解读边界均在其中。原数据、模型、损失和权重格式保持不变。

# PyTorch 2.7.0 + CUDA 12.8 适配版

本版根据环境截图适配：**PyTorch 2.7.0+cu128、CUDA available=True、NVIDIA RTX PRO 6000 Blackwell Workstation Edition**。截图没有给出 Python 小版本和操作系统，因此没有假设或要求重装你的环境。

三个基线按本次要求调整；保持原始数据生成、布局分组、随机种子、文件格式和统一 Dataset。开题报告依据为《开题报告(7).pdf》3.1.2、3.2.4 和 5.1 节；数据场景仍采用之前的扩展网格技术手册，不退回报告早期的 90×90 m。

## 1. 在你的环境中先运行

保留现有 torch，不执行 `pip install --upgrade torch`：

```bash
cd uav_torch
python -m pip install -r requirements.txt
python check_environment.py --device cuda --strict
python smoke_test.py --device cuda --strict --out smoke_gpu.json
```

`requirements.txt` 只补充 h5py，不会把已安装的 cu128 换成 CPU 或其他 CUDA 构建。代码只使用 PyTorch 内置算子，不需要 torchvision、scipy、sklearn、flash-attn 或自编译 CUDA 扩展。

`check_environment.py` 实际执行 CUDA FFT、STFT、Transformer 反向传播和 scatter_reduce；并非仅检查 `cuda.is_available()`。`smoke_test.py` 继续运行 IF 数据生成、统一 Dataset、微多普勒处理、三个基线、两个网络的 optimizer step。

若确实要另建环境，才使用官方安装命令：

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

PyTorch 2.7 官方发布说明明确提供 Blackwell 和 CUDA 12.8 支持：[官方说明](https://pytorch.org/blog/pytorch-2-7/)。不要因本工程而换成 cu126。

## 2. 三个基线

| 命令名 | 本版实际结构 | 微多普勒的使用 |
|---|---|---|
| `traditional` / `traditional_md` | 真正的 DBSCAN（core/border/noise）→匈牙利关联→EKF | 观测谱特征相似度加入关联代价；识别分数 Pr 调整量测噪声；与跨站/轨迹支持联合判别 |
| `cnn` / `cnn_lstm_md` | RD CNN＋单向两层 LSTM；微多普勒谱 CNN＋单向 LSTM；联合输出头 | 先用观测位置对齐历史候选，再提取谱图时序特征，联合预测真假类别 |
| `pg` / `perception_nophysics` | 深度可分离 Conv→BN→ReLU/残差块→2 层4头空间 Transformer；4 层8头因果时间 Transformer；状态 MLP；拼接融合 | 使用同一输入 RD、点云和状态；不额外提供仿真标签。没有另加独立 MD 分支，MD 信息存在于共享 RD 中 |

第三个基线保留报告中的 **Fphy 状态特征编码**，因为本次要求是删除物理损失和不确定性权重，而不是删除输入状态。Fs、Ft、Fphy 采用拼接再 FC 融合。

两个学习基线均使用固定监督损失：

`Ldet = Lclass + Lposition + 0.25 * Lvelocity`

没有 Lgeo、Lprop、Lmotion、LRCS，没有 Adaptive Weight Generator、可学习损失尺度、sigma/log_sigma 分支或 Gaussian NLL。已删除旧版仍存在的 NLL 项，不只是把系数改小。

`cnn_bilstm.py` 仅保留旧导入名的兼容别名，实际实现位于 `cnn_lstm.py`，两个 LSTM 均 `bidirectional=False`。旧网络 checkpoint 与新结构不兼容，需要重训；加载入口会明确拒绝旧版本权重。

## 3. 数据要求保持什么不变

以下五个核心文件与上一版 **SHA-256 完全一致**，单测逐项检查：

- `config.py`
- `scene_torch.py`
- `radar_torch.py`
- `tensor_utils.py`
- `generate_torch.py`

因此保留：300×300 m、2 m 网格、S0—S4、四类轨迹、3/5/8/12 基站、1—8 目标、20 fps、原路径/雷达模型、原随机数实现、原 HDF5/PT 字段，以及先按布局分组后构造窗口的规则。

20 个布局/场景时仍为 70/15/15；同布局的四个轨迹 episode 不跨 split。`--calibration` 的独立校准布局逻辑也不变。新脚本不会随机重新划分你的既有数据。

`UAVDataset` 仍是三种方法唯一的数据入口：内存 tensor、PT mmap、HDF5 三种后端保留；CPU 工人读文件，主进程再将 tensor 送入 GPU。模型只接收 `inputs`，`targets` 不传入模型。

**新增但不落盘的字段：**Dataset 根据现有 manifest 的雷达配置生成 `inputs['radar_meta']`；训练/推理主进程调用共享 `prepare_micro_inputs()`，得到 `md_spectrum`、`md_features`、`md_mask`。这些都是 tensor，由同一批观测计算，不额外读取真值。原始 HDF5 不需要改格式或补写标签。

## 4. 微多普勒处理是怎样实现的

统一流程：带噪点云距离选取复 RD 距离门 → Doppler 逆 FFT 得到近似窗内慢时间信号 → 用**测得的**径向速度消除主体 Doppler → `torch.stft` → 频带能量、展宽、熵、平坦度、时间变化与质量特征。

- 不读取标签、真实目标 ID、反射面 ID、真实 RPM 或真实旋翼半径来计算识别分数。
- 原数据的候选槽位逐帧打乱，不能直接把第 p 槽当成同一目标。CNN 使用当前候选为锚，在历史窗口内做位置门控与互为最近邻匹配；没有使用真值 ID 对齐。
- 所有窗口只到当前帧；单向 LSTM 和因果 Transformer 不读取当前帧之后的数据。
- 传统 Pr 是**未校准的启发式旋翼证据分数**，不是已训练/校准的概率；若调阈值，仅使用训练或验证集。
- 动态鬼影可以继承真实目标的微多普勒，代码没有人为将所有鬼影的旋翼信号清零。传统方法联合跨站和运动一致性，不能把“有旋翼边带”直接等同于“真目标”。

当前 STFT 从保存的 RD 反推窗内信号，并非新增高采样率阵列原始流；RD 也经过距离重采样。默认 64 chirps、25 us 的 CPI 只有 1.6 ms，不能据此精确估计 50—100 Hz 转速周期。此处使用可见侧带/展宽证据，不声称完成精确 RPM 估计。

## 5. 原有数据能否继续用

| 原数据 | 本版处理 |
|---|---|
| `mode=if`、`micro_doppler=True`、chirps≥16 | 直接使用原 manifest 与分片，不改数据，不改划分 |
| 原快速 `mode=rd` 或未生成旋翼调制 | 仍能读取，但不能用来证明微多普勒基线效果 |
| 仅做兼容检查或无微多普勒消融 | 显式加 `--allow-no-micro`；MD 特征为零，Pr=0.5，不伪造信号 |
| 原来的未完成生成计划 | 用下面的兼容迁移工具更新代码指纹后继续运行；种子、jobs、split、config 都保留 |

例如，旧数据只是运行检查：

```bash
python train.py --manifest examples/demo_data/manifest.json --model cnn --allow-no-micro --window 4 --stride 4 --epochs 1 --workers 0 --device cuda --out runs/legacy_check
```

如果原数据只有快速 RD，确实需要在同样场景与划分规则下用原来就存在的 IF 模式生成正式微多普勒实验数据，不能从不含旋翼信号的数据里恢复出真实微多普勒。

继续旧计划：

```bash
python resume_compatible_plan.py --out data/your_existing_dataset
python generate_torch.py run --out data/your_existing_dataset --device cuda
```

该工具仅接受已知上一版源码指纹，核验上述五个文件未改动，备份为 `plan.before_torch27.json`，只更新 plan 的 implementation_hash。未知版本或核心仿真已被修改时拒绝迁移，不会跳过校验强行续跑。已生成的分片不改写。

## 6. 最小训练验证：包内 IF 样例

已附 `examples/if_demo/`：S1、12 个 episode、96 帧，独立 train/val/test 布局；只用于调通程序。

```bash
python train.py --manifest examples/if_demo/manifest.json --model cnn_lstm_md --device cuda --window 4 --stride 4 --epochs 1 --batch-size 2 --workers 0 --out runs/cnn_check
python train.py --manifest examples/if_demo/manifest.json --model perception_nophysics --device cuda --window 4 --stride 4 --epochs 1 --batch-size 2 --workers 0 --out runs/pg_check
python evaluate.py --manifest examples/if_demo/manifest.json --model traditional_md --device cuda --window 4 --stride 4 --out runs/traditional_check.json
python evaluate.py --manifest examples/if_demo/manifest.json --model cnn_lstm_md --checkpoint runs/cnn_check/last.pt --device cuda --window 4 --stride 4 --out runs/cnn_check/test.json
```

正式研究仍用 8/16/32 帧窗口。候选点分类/定位及网格指标接口沿用原工程，没有改成新的检测框标签体系。

## 7. 正式数据生成与流水线

原大规模命令继续适用。为了有真实合成的旋翼调制，本次三基线实验选择 IF 模式：

```bash
python generate_torch.py plan --out data/full_if --layouts 20 --frames 2000 --backend h5 --mode if
python generate_torch.py run --out data/full_if --device cuda --frame-chunk 2 --shard-frames 128
```

共 80 万帧，超过原 20 万帧下限，每 episode 100 s。IF 模式算力和存储开销较大；先跑上面的短样例。不要在只有 96 帧开发数据的结果上声称达到论文性能。

多卡生成（原分工不变）：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 generate_torch.py run --out data/full_if --device cuda --frame-chunk 2
python generate_torch.py merge --out data/full_if
```

单卡训练与 DataLoader：

```bash
python train.py --manifest data/full_if/manifest.json --model cnn --device cuda --window 16 --stride 8 --batch-size 4 --workers 4 --epochs 30 --out runs/cnn
python train.py --manifest data/full_if/manifest.json --model pg --device cuda --window 16 --stride 8 --batch-size 4 --workers 4 --epochs 30 --out runs/pg
```

Linux/WSL2 上的两卡 DDP：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 train.py --manifest data/full_if/manifest.json --model pg --device cuda --window 16 --batch-size 4 --workers 4 --epochs 30 --out runs/pg_ddp
```

Windows 原生环境请先使用单卡；本 runner 的 CUDA DDP 使用 NCCL，需要 Linux/WSL2。截图本身没有证明操作系统或多卡数量，不应直接假设本机具备这些条件。

`--follow data/full_if` 继续支持读取已完成 episode、每 epoch 固定快照；多卡 rank 0 广播同一快照。正式比较应冻结同一 manifest、窗口、随机种子与训练预算，而不是三个模型分别读取不同进度的流式数据。

## 8. 本次验证与仍保留的边界

- 在 **PyTorch 2.7.0+cpu** 下执行 FFT、STFT、Transformer backward、scatter_reduce 与三个基线。
- 19 项检查中 18 项通过，CUDA 检查因本执行环境无 GPU 跳过。
- 采用 IF 数据完成两个学习模型训练、EMA、权重保存与统一评价；详细结果见 `VALIDATION.md`。
- 当前执行容器限制跨进程 socket，DataLoader `workers=2` 检查受阻；`workers=0` 已通过，多进程和多卡需本机验证。
- 没有连接到你的 RTX PRO 6000，因此不声称已在该实体显卡上实测。请运行最上面的 `smoke_test.py --device cuda --strict`，它会产出真实的本机检查结果。
- 旧工程的合成测角、路径裁剪、简化微多普勒、非全阵列观测等边界保留，没有借版本适配偷偷改动数据难度。
- 传统方法仍按 Dataset 窗口重置跟踪器；不是整段轨迹 ID/MOTA 基准。两个网络仍沿用候选点输出接口，未新写全阵列/纯 RD 密集检测器。

旧版完整数据说明保存在 `docs/README_original.md`；其中的旧模型/旧损失描述已被本 README 取代。
