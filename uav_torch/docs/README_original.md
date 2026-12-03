# 无人机定位：PyTorch 数据建模与统一训练接口

依据《低空无人机多径鬼影抑制实验数据生成与统一评测技术手册 V3.0 扩展网格版》（上传的 document.pdf）与本次要求编写。主要交付是 **tensor 数据生成与统一 Dataset 工程**，附传统方法、CNN+BiLSTM+Attention、PG-STGSNet 结构原型的训练接入例子。

**实现状态：**几何、功率、RD/IF、点云与网格均使用 PyTorch。内存与 `.pt` 后端不经过 NumPy；HDF5 仅在持久化边界使用 CPU tensor 的共享 NumPy 视图。没有把此前 NumPy 仿真器简单包装成 tensor。

**范围：**这是研究开发基座，不是文档全套实验已完成。测角仍是带噪几何观测；未实现 8×8 阵列波束形成与从 RD 检出的真实点云。PG-STGSNet 是可前向/反向传播的结构原型，训练示例未实现四项物理损失及三阶段研究训练。下面逐项说明，避免将示例当作完整论文复现。

## 第 1 步：安装环境

建议 Python 3.10+。先按计算机的 CUDA/驱动配置安装 [官方 PyTorch](https://pytorch.org/get-started/locally/)，再在本工程目录执行：

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

没有 GPU 也能运行。代码实测环境是 Python 3.12、PyTorch 2.14.0+cpu、h5py 3.16.0。

## 第 2 步：文件结构

下载包已按示意图拆好文件，不需要逐段复制粘贴。

| 文件 | 用途 |
|---|---|
| `config.py` | SI 单位参数、字段协议、数据与源码指纹 |
| `scene_torch.py` | S0—S4、四类轨迹、基站、有限反射面与三阶路径 |
| `radar_torch.py` | 雷达方程、带噪观测、RD/IF、FFT、网格标签 |
| `dataset_torch.py` | **唯一 Dataset 类 `UAVDataset`**、三个后端、跨分片读取、padding、DataLoader |
| `generate_torch.py` | 生成计划、分片生产、断点跳过完整 episode、多进程分工、manifest |
| `train.py` | 两个学习模型的统一训练入口、Adam、余弦退火、EMA、DDP、生产者跟随 |
| `baselines/__init__.py` | 空文件 |
| `baselines/traditional.py` | 纯 torch 聚类、Hungarian、距离/角度/径向速度 EKF |
| `baselines/cnn_bilstm.py` | CNN+BiLSTM+Attention 接入例子 |
| `baselines/pg_stgsnet.py` | PG-STGSNet 结构原型 |
| `baselines/common.py` | 共享确定性归一化、空间编码和输出头 |
| `tensor_utils.py` | 计数式随机数、设备迁移、批次拼接 |
| `evaluate.py` | 三种方法统一评价接口 |
| `examples/in_memory.py` | 不落盘的生成→Dataset→前向→反向示例 |
| `tests/test_pipeline.py` | 几何、FFT、张量接口和数据一致性检查 |
| `examples/demo_data/` | 96 帧 HDF5 开发样例，含 train/val/test 独立布局 |
| `examples/test_results.txt`、`VALIDATION.md` | 实际验证记录与尚未验证的部分 |

以下命令均在 `uav_torch` 目录执行。

## 第 3 步：先跑纯内存 tensor

```bash
python examples/in_memory.py --device cpu
# 已安装 CUDA 版 PyTorch 且有可用 GPU 时：
python examples/in_memory.py --device cuda
```

该流程不经过磁盘、不经过 NumPy。raw tensors 可驻留 GPU，`UAVDataset` 直接切片，然后同一批张量分别传给两个网络，计算损失并反向传播。

GPU 内存后端必须 `num_workers=0`；DataLoader 工人不能安全地按普通 CPU 加载方式复制 GPU 仿真器。代码对此有显式检查。

最小调用示例：

```python
from config import Config
from scene_torch import Scene
from radar_torch import generate_chunk
from dataset_torch import UAVDataset, make_loader

cfg = Config(range_bins=128, n_chirps=64)
scene = Scene("S2", device="cuda", duration=2.0, config=cfg)
raw = generate_chunk(scene, start=0, frames=40)
records = [{"episode_id": 0, "group_id": 0,
            "split": "train", "tensors": raw}]
dataset = UAVDataset(memory=records, window=16, stride=1)
loader = make_loader(dataset, batch_size=2, workers=0)
batch = next(iter(loader))
inputs, targets = batch["inputs"], batch["targets"]
# prediction = model(inputs)  # 绝不把 targets 传给模型
```

## 第 4 步：生成开发级分片数据

```bash
python generate_torch.py plan --out data/smoke --levels S0 S1 --layouts 3 --frames 32 --backend pt --range-bins 64 --chirps 16 --max-paths 4
python generate_torch.py run --out data/smoke --device cpu --frame-chunk 4 --shard-frames 16
```

得到 24 个独立 episode、768 帧。每布局四个 episode 覆盖四类轨迹；多目标场景每个 episode 还会轮换各目标轨迹类型。

- `--backend pt`：纯 torch 分片，`torch.load(weights_only=True, mmap=True)` 延迟映射，避免 HDF5 转换。
- `--backend h5`：兼容 HDF5，默认 LZF 压缩，工人进程各自独立打开文件。
- 两种后端返回**同名、同形状、同 dtype 的 tensor 字典**。
- 每个 shard 按帧分块写入；不先分配整个百万帧数据集。
- 文件写完并关闭后原子改名；episode 的全部分片完成后才发布 ready JSON。训练者看不到半成品。
- CPU 写线程与后续生成重叠；写队列有界，避免生成过快撑爆内存。这不是把同一个 HDF5 文件交给多个线程同时写。
- 断点重跑跳过已完整发布的 episode；中途失败的 episode 从头重建，不复用半个轨迹。

生成器记录参数指纹和生成源码 SHA-256。规划后若修改生成源码，`run` 会要求新建数据目录/计划，以免一个数据集混入不同仿真逻辑。

## 第 5 步：大规模 GPU 生成

```bash
# S0—S4，每等级20布局，每布局4个episode，每episode2000帧（100 s）
# 共 5 × 20 × 4 × 2000 = 800000 帧，超过手册的200000帧下限。
python generate_torch.py plan --out data/full --layouts 20 --frames 2000 --backend h5 --mode rd
python generate_torch.py run --out data/full --device cuda --frame-chunk 8 --shard-frames 128
```

规划命令只写很小的 JSON，并输出空间估算；不会立即生成大数据。

默认 256×64 复 RD、最多 12 站，仅 RD 加紧凑网格的保守未压缩上界约 **1.91 TB（1.73 TiB）/ 80 万帧**；实际站数较少且网格可压缩，真实体积取决于场景。相位噪声 RD 不一定易压缩。包内没有生成 80 万帧数据，也没有宣称大规模吞吐已经实测。

100—200 s 的正式 episode 使用 2000—4000 帧。更长总量应增加布局/episode，不能把 `--frames 200000` 当成一个 10000 s 的螺旋轨迹；代码限制单 episode 不超过 200 s。

多卡生产：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 generate_torch.py run --out data/full --device cuda --frame-chunk 8 --shard-frames 128
python generate_torch.py merge --out data/full
```

每 rank 按 `jobs[rank::world_size]` 分配不重叠的 episode，一卡一个生成进程，一进程独立分片，不共享 HDF5 writer。噪声计数器绑定 episode seed、帧号与观测位置，不依赖 rank 编号；调小 `frame-chunk` 不会改变同一设备的样本定义。

默认 `mode=rd` 是高吞吐近似峰核；需要实际采样 IF + FFT 时，先少量验证：

```bash
python generate_torch.py plan --out data/if_check --levels S1 --layouts 3 --frames 16 --backend pt --mode if --range-bins 128 --chirps 64 --max-paths 4
python generate_torch.py run --out data/if_check --device cuda --frame-chunk 1 --shard-frames 8
```

IF 的计算量远大于直接 RD；通过 `Config.path_tile`、`Config.sensor_tile` 以及 `--frame-chunk` 控制显存。CUDA FFT 使用 complex64；几何/功率用 float32，传播相位归约时使用 float64 后转回 float32。没有用半精度 FFT 冒充加速。

## 第 6 步：同一 Dataset 训练三个方法

先用已附带样例走通：

```bash
python train.py --manifest examples/demo_data/manifest.json --model cnn --out runs/cnn --device cpu --window 4 --stride 4 --epochs 1 --workers 0 --steps-per-epoch 2
python train.py --manifest examples/demo_data/manifest.json --model pg --out runs/pg --device cpu --window 4 --stride 4 --epochs 1 --workers 0 --steps-per-epoch 2
python evaluate.py --manifest examples/demo_data/manifest.json --model traditional --window 4 --stride 4 --out runs/traditional.json
```

4 帧窗口仅用于开发样例。研究训练用手册的 8、16、32 帧窗口，并保证比较时一致：

```bash
python train.py --manifest data/full/manifest.json --model cnn --out runs/cnn_full --device cuda --window 16 --stride 8 --epochs 30 --batch-size 8 --workers 4
python train.py --manifest data/full/manifest.json --model pg --out runs/pg_full --device cuda --window 16 --stride 8 --epochs 30 --batch-size 8 --workers 4
```

两模型读取同一 manifest、同一 `UAVDataset`、同一标签、同一归一化。DataLoader 随机序列使用独立显式种子，避免模型参数初始化消耗 RNG 后导致模型间样本顺序改变。

训练输出 `last.pt`、`training_log.json` 和每个 epoch 的 `snapshot_*.json`。checkpoint 包含模型、EMA、优化器和数据指纹。没有附带经过有效训练的预训练权重。

学习模型统一评价：

```bash
python evaluate.py --manifest examples/demo_data/manifest.json --model cnn --checkpoint runs/cnn/last.pt --window 4 --stride 4 --out runs/cnn_test.json
python evaluate.py --manifest examples/demo_data/manifest.json --model pg --checkpoint runs/pg/last.pt --window 4 --stride 4 --out runs/pg_test.json
```

当前评价校验配置指纹与窗口长度。鲁棒性研究若有意改变雷达/数据配置，应显式扩展兼容性检查，而不是偷偷混用不同 RD 表征。

## 第 7 步：DataLoader / DDP / 生成训练流水线

多卡训练：

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 train.py --manifest data/full/manifest.json --model pg --out runs/pg_ddp --device cuda --window 16 --epochs 30 --batch-size 4 --workers 4
```

- 每 rank 一个训练 GPU；DataLoader 工人只读 CPU 数据。
- 采用 `spawn`、进程独立文件句柄、句柄 LRU、`persistent_workers` 和预取。
- CPU pin memory 配合主进程 `.to(device, non_blocking=True)`。
- 训练 `DistributedSampler.set_epoch()` 每 epoch 更新；验证使用不重复补齐的分布式 sampler，再归约计数。
- `--batch-size` 是**每 rank**批量；改变卡数时同步核算总训练预算。DDP 训练 sampler 在不能整除时会补少量样本，验证不会重复计数。
- 不在 Dataset 的 `__getitem__()` 内生成 CUDA 回波。

生成和训练并行运行（下面为 Linux 两个终端例子）：

```bash
# 终端 A：GPU 0 不断产生完整 episode
CUDA_VISIBLE_DEVICES=0 python generate_torch.py run --out data/full --device cuda

# 终端 B：GPU 1 读取已完成的 episode；每 epoch 更新一致快照
CUDA_VISIBLE_DEVICES=1 python train.py --follow data/full --model pg --out runs/pg_stream --device cuda --window 16 --epochs 30 --workers 4
```

`--follow` 等待至少一个完整 train 和 val episode；每个 epoch 仅使用固定快照。DDP 由 rank 0 扫描并广播，保证所有 rank 看到相同列表。不会读正在追加的文件，不需要让多个进程共享一个正在写入的 HDF5 句柄。

流式训练适合开发。**正式比较三个模型时使用同一冻结 manifest/快照**，不能各自跟随到不同的数据规模后比较结果。

Windows 使用 PowerShell 的环境变量语法，并确保自写入口有 `if __name__ == '__main__':`。命令行脚本已包含入口保护。

## 统一 tensor 协议

令 N=批大小，T=历史窗口，B=批内最大基站数，P=批内最大路径候选数，K=最大目标数。输入和标签严格分开。

| `batch['inputs']` 字段 | Shape | dtype / 含义 |
|---|---|---|
| `rd_data` | `[N,T,B,2,H,W]` | float32，实/虚部；H=距离、W=速度 |
| `point_cloud` | `[N,T,B,P,12]` | float32，SI 观测与量测标准差 |
| `point_mask` | `[N,T,B,P]` | bool，实际检测到的点 |
| `phys_state` | `[N,T,B,7]` | float32，由观测估计的状态代理 |
| `bs_positions` | `[N,T,B,3]` | float32，基站 xyz |
| `bs_mask` | `[N,T,B]` | bool，真实基站与 padding 区分 |
| `time`、`frame_id` | `[N,T]` | float32 秒、int64 帧号 |

| `batch['targets']` 字段 | Shape | dtype / 含义 |
|---|---|---|
| `labels` | `[N,B,P,26]` | float32，保留路径真值，仅最后一帧 |
| `label_mask` | `[N,B,P]` | bool，有效几何路径，包含未检测路径 |
| `grid_labels` | `[N,B,150,150]` | uint8，0空/1真/2鬼影/3杂波 |
| `grid_owner` | `[N,B,150,150]` | int16，对应 labels 的路径槽位，空格=-1 |
| `truth_state` | `[N,K,6]` | float32，真实 xyz、vx/vy/vz |
| `target_mask` | `[N,K]` | bool，真实目标与 padding 区分 |

额外 `episode_id`、`group_id` 也是 tensor，只用于审计分组。模型调用统一为 `prediction = model(batch['inputs'])`。

原手册 RD 最后一维为 2，本工程统一改成 channel-first。HDF5 也保存同一布局，不在每次训练时反复转置。网格由密集 C 通道改为无损 class+owner 编码，避免重复存储大量 one-hot、速度和 ID。

`expand_grid_targets(targets)` 可在当前设备重建 one-hot 占用标签、目标 ID 与格内速度；格心为 `(2*x+1, 2*y+1)`。one-hot 是真值占用，不是网络预测的不确定性。碰撞优先级是真目标 > 鬼影 > 杂波，同类选择最低槽位；同格多个目标不能全部用一个 owner 表达。

所有字段顺序见 `config.py`。point 的 12 项是 xyz、距离、方位、俯仰、径向速度、SNR、四项量测标准差。labels 保存路径 ID、反射面序列、阶数、真实/镜像位置、速度、往返路径长、相对功率、Doppler、入射角、RCS、SNR 与速度混叠标志。

## 仿真模型与手册对应关系

### 场景 / 运动

- 区域 300×300 m，2 m 网格，20 fps；3/5/8/12 基站，1—8 目标。
- S0 地面；S1 地面+单墙；S2 地面+两平行墙或 L 形墙；S3 地面+四面墙；S4 地面+五面建筑墙+一面移动车辆板。
- 默认目标数量和参考 SNR 范围按手册场景表。`--bs`/`--targets` 是明确的覆盖选项，用于基站数/目标数对照。
- 矩形、圆、8 字、`r0+k*t` 螺旋均实现；螺旋通过约束 k 的可行区间保持区域内，不再使用上一版的扩张后回缩替代公式。
- 位置扰动是带限正弦扰动，不是独立高斯随机游走；其导数尺度由速度扰动参数控制。另有持续 1—5 s 的平滑机动位移。
- 每 episode 中各目标有独立 RCS、3000—6000 rpm、2—4 叶片；高度采样在手册范围的内部，预留抖动/机动余量。
- 12 基站的后四个边界点是工程补充，使用不重复坐标；手册没有给出这四点的唯一坐标。

### 路径 / 功率

有限平面用中心、法向、两条切向和宽高表示。逐次镜像后反向求交，检查反射点位于有限面内、反射几何有效。S0 最多一阶，S1/S2 最多二阶，S3/S4 最多三阶。相邻两次不能反射同一面。

往返假设为沿同一折线路径互易传播：单程 L，往返 D=2L，等效距离 r=L。`fd=2*vr/lambda`，`fb=2*slope*r/c+fd`。动态反射面参与镜像导数，因此影响 Doppler。

Fresnel TE 极化、粗糙度衰减、RCS/r⁴ 衰减均为 tensor 运算。单程反射场增益乘积 gamma 的往返增益是 gamma²；相对功率用 `RCS*|gamma²|²/r⁴`。因手册未给出完整发射功率、噪声系数等，保存的是相对功率，不能称为绝对 dBm。

默认每目标每站保留直达及最强的最多 11 条反射路径。这是明确的路径裁剪近似，可提高 `--max-paths`；“枚举三阶”不等于把全部三阶弱路径都存下来了。没有闭合建筑遮挡、绕射、漫反射或去回程不同路径的组合。

### 雷达参数 / 采样

| 参数 | 手册原值 | 当前覆盖配置 |
|---|---:|---:|
| 载频 | 77 GHz | 77 GHz |
| 带宽 | 1 GHz | 250 MHz |
| chirp 周期 | 50 us | 25 us |
| 采样率 | 10 MHz | 80 MHz |
| 保守无模糊距离 | 37.47 m | 599.58 m |
| 单 PRF 无模糊速度 | ±19.47 m/s | ±38.93 m/s |
| RD 保存范围 | 未统一说明 | 0—550 m |

保守距离按 `c*fs/(4*slope)` 计算。原参数无法覆盖完整场景，因此当前覆盖配置是有说明的修改。带宽对应原生距离分辨率约 0.60 m；保存到 256 行 RD 后，行间距约 2.15 m，不能混称。

`mode=rd` 直接生成复 RD 近似峰核与噪声；`mode=if` 合成 chirp 内采样、叠加噪声、Hann 窗、`torch.fft.fft2`、慢时间 fftshift，正距离半谱插值到统一尺寸。

IF 包含简化旋转点散射微多普勒（每叶片一个散射点，场幅系数 0.12 为新增假设）；快速 RD 模式不包含旋翼边带。两模式的峰形与 SNR 标度不同，禁止混入同一配置数据集。超界距离路径保留几何标签但不进观测；速度超界发生 PRF 混叠，标签保留物理速度并记录标志。

### 点云与状态：重要边界

点云由真实/镜像几何加噪声生成，检测概率为 SNR 的 sigmoid 函数；角度标准差默认 0.5°。这是**合成传感器模型**，并非真实 8×8 阵列+CFAR+测角链路。它没有从 RD 精确恢复出的全部噪声假峰，也不能保证低 SNR 的真实传感器误差分布。

`phys_state` 由观测统计得到，两个代理量是低 SNR 点占比和低径向速度点占比；检测数量也只是观测代理，不能当成准确 Npath 真值。这使训练输入不直接读取仿真标签。候选路径会逐帧随机打乱，避免网络靠“第一个槽一定是真目标”猜标签。

## 数据划分 / 公平比较

先按整个建筑布局分组，再生成四类轨迹 episode，然后再构造历史窗口。相邻帧、同布局的不同轨迹不会落在 train 和 test 两侧。历史窗口能跨同一 episode 的 shard，不能跨 episode 或 split。

20 布局/等级时为 14 train、3 val、3 test，即 70/15/15。小开发集会有整数比例偏差。加 `plan --calibration` 会从原 3 个 val 布局中单独划出 1 个 calibration，得到 70% train、10% val、5% calibration、15% test；校准集不与最终测试混用。

当前默认测试是未见布局，不能因此声称完成 V1—V4 全部研究实验。固定物理尺度归一化不需要从测试数据拟合统计量。各模型均可访问同一套输入，使用哪些特征是结构差异，不额外提供标签或模拟真值状态。

## 模型与评价例子的实际范围

传统例子为多站距离邻域连通聚类（DBSCAN min_samples=1 等价分量，再做不同基站支持门控）+Hungarian+EKF。为了在随机窗口 Dataset 中公平调用，传统例子在每个窗口起点重置轨迹状态；它不是整段 episode 的连续 ID 跟踪评测。没有把它称为已经实现 CA-CFAR+EKF 的全部链路。

两个学习模型都使用 RD 时空特征融合当前候选点，输出类别、候选点位置/速度、位置 log_sigma。它们是**候选点分类/修正**接入例子，不是已经能从纯 RD 检出全部目标的密集网格网络。

PG 原型包括 Depthwise CNN、2 层/4 头空间注意力、4 层/8 头因果时间 Transformer、物理状态 MLP 和门控。缺少正式的 Lgeo/Lprop/Lmotion/LRCS、自适应损失尺度、三阶段训练和 A→D 消融。`train.py` 使用共同的监督分类、位置、速度与高斯 NLL 示例损失；不能将这条命令的结果标成完整 PG-STGSNet 论文性能。

当前指标是候选点四类混淆矩阵、真目标候选点 Precision/Recall/F1、正确分类真目标点的位置/速度 RMSE、每站真目标二值网格 F1/IoU/Accuracy。**RMSE 不统计漏检；点级重复观测不是目标级一对一匹配。**稀疏网格的 Accuracy 接近 1 也可能只是空格很多，应看 F1/IoU。

未实现正式目标级 AP、GSR、MOTA/MOTP、ECE/校准、完整实时性和全部鲁棒性消融。数据字段保留了开展这些实验所需的关键几何真值，但指标定义与训练研究仍需后续实现。

## 实施依据

- [PyTorch Dataset、DataLoader、pin_memory 与 DistributedSampler](https://docs.pytorch.org/docs/stable/data.html)
- [PyTorch 多进程与 CUDA 使用说明](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html)
- [h5py read_direct/write_direct 与分块数据集](https://docs.h5py.org/en/stable/high/dataset.html)
- [h5py 多线程全局锁说明](https://docs.h5py.org/en/stable/threads.html)

HDF5 不接受 CUDA tensor 直接读写。本实现只在 HDF5 边界借用 tensor-owned CPU 缓冲，并非“GPU 到磁盘全程零拷贝”；`.pt`/内存路径则不需要 NumPy API。
