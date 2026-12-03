# 原网络第 5 轮之后：物理引导微调补丁

本补丁针对此前交付的 `torch27-md-v1`，在原项目根目录新增文件即可使用。实现的是“原网络 + 几何/运动损失”的兼容微调阶段：**完整加载旧网络权重，不重置训练过的残差头，不改变原数据、划分、模型结构及三个基线入口。** 本次没有实现新 EKF 状态残差结构、功率/RCS 或自适应权重；它们应在本轮消融验证之后单独加入。

## 1. 新增文件及安装

将压缩包中 `uav_torch/` 内的文件合并到原项目根目录，确保 `train_physics.py` 与原 `train.py` 同级，不要放成双层 `uav_torch/uav_torch`。

| 文件 | 功能 |
|---|---|
| `dataset_physics.py` | 继承同一个 UAVDataset，只读补充前一帧监督；沿用原张量和分片 |
| `physics_losses.py` | 原监督目标、几何损失、运动损失、DDP 有效计数归一化 |
| `physics_runtime.py` | 两次因果前缀前向、冻结 BN 统计、统一诊断评价 |
| `train_physics.py` | 权重初始化微调、完整 epoch 边界续训、raw/EMA 验证和最佳模型 |
| `evaluate_physics.py` | 新旧 checkpoint 的统一附加评价 |
| `plot_physics.py` | 读取真实训练日志，输出对照折线 PNG/PDF |
| `check_physics_compat.py` / `physics_base_fingerprints.json` | 检查原代码是否与验证基准一致 |
| `tests/test_physics.py` / `tests/ddp_physics_check.py` | 数值、因果、匹配和分布式归一化检查 |

沿用原 PyTorch 2.7 环境及 h5py。绘图另外需要 matplotlib。不要为使用补丁重装正在工作的 CUDA/PyTorch 环境。

```bash
python check_physics_compat.py
python -m unittest discover -s tests -p test_physics.py -v
```

若兼容检查列出差异，先对照列出的文件；不要强行忽略结构/字段变化。checkpoint 的模型名、baseline_revision、雷达配置和窗口长度还会在训练启动时再次检查。

## 2. 先保存原第 5 轮结果

下文假定：
- 数据索引是 `data/manifest.json`；替换成你的真实路径。
- 第 5 轮权重是 `runs/pg/last.pt`；替换成你的真实路径。
- 原训练 window=16、stride=8；必须与实际实验一致。
- 原模型是 pg；CNN 使用 `--model cnn` 及它自己的 checkpoint。

原脚本每轮覆盖 `last.pt`，未保存每一轮，也没有自动生成 best。不要假定存在 `epoch_005.pt` 或 `best.pt`。原循环 epoch 从 0 计数，所以训练 5 轮后 checkpoint 的 epoch 通常是 4。

```bash
python evaluate_physics.py --manifest data/manifest.json --checkpoint runs/pg/last.pt --split val --weights model --stride 8 --batch-size 4 --device cuda --out runs/pg_before_physics_raw.json
python evaluate_physics.py --manifest data/manifest.json --checkpoint runs/pg/last.pt --split val --weights ema_model --stride 8 --batch-size 4 --device cuda --out runs/pg_before_physics_ema.json
```

这一步只评价，不更新权重。`--weights auto` 对旧 checkpoint 默认 EMA，对新 checkpoint 使用其中记录的验证集选择。

## 3. 首先做 A / B 两组等预算实验

两个命令从同一份第 5 轮权重开始，均重新建立微调优化器和余弦调度器。`--epochs 10` 表示**再训练 10 轮**，日志 total_epoch 显示 6–15，不是总计训练 10 轮。

### A：保持原监督目标继续训练

```bash
python train_physics.py --manifest data/manifest.json --init-checkpoint runs/pg/last.pt --model pg --init-weights model --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 0 --device cuda --lr 3e-5 --lambda-geo 0 --lambda-motion 0 --out runs/pg_A_supervised
```

### B：监督 + 几何约束

```bash
python train_physics.py --manifest data/manifest.json --init-checkpoint runs/pg/last.pt --model pg --init-weights model --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 0 --device cuda --lr 3e-5 --lambda-geo 0.05 --lambda-motion 0 --warmup-epochs 2 --out runs/pg_B_geometry
```

先用 `--steps-per-epoch 10 --val-batches 2 --epochs 2` 做流程检查，并更换独立 smoke 输出目录。正式对比删除 steps/val 限制。小样本检查结果不是论文实验结果。

`--workers 0` 验证成功后再尝试 2/4。不要覆盖原基线目录。新训练入口默认冻结 BatchNorm 的 running mean/variance（affine 参数仍训练），以保证时序前缀因果性且避免一次 step 更新两次 BN；A/B/C/D 全部采用同一规则，因此 A 是“本微调协议的监督对照”，不是逐项复制原训练脚本的训练状态。

## 4. 再做 C / D 运动约束

C：
```bash
python train_physics.py --manifest data/manifest.json --init-checkpoint runs/pg/last.pt --model pg --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 0 --device cuda --lr 3e-5 --lambda-geo 0 --lambda-motion 0.02 --warmup-epochs 2 --out runs/pg_C_motion
```

D：
```bash
python train_physics.py --manifest data/manifest.json --init-checkpoint runs/pg/last.pt --model pg --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 0 --device cuda --lr 3e-5 --lambda-geo 0.05 --lambda-motion 0.02 --warmup-epochs 2 --out runs/pg_D_both
```

运动项比较同一窗口中“前 T−1 帧输入的末帧预测”和“前 T 帧输入的末帧预测”，两次前向都参与反传。不是比较同槽位，也不是跨 batch 拼接轨迹。缺点是额外前向及反向计算，实际耗时须记录。

配对过程：同站观测坐标 → 双向最近邻 → 10 m 距离门控 → 有效时差 → 训练标签筛掉非真实/不同 ID 的错误边。GT ID **只拒绝已匹配错边，绝不用于选择匹配、前向输入和推理**。该运动 loss 的监督条件必须写入论文。它不是匈牙利跟踪器或新 EKF 先验。

`motion` count 记录有效标量分量数，除以 6 是关联边数。若长期为 0，首先排查可见性、匹配门控和时差，而不是增加权重。`--motion-pos-scale 1 --motion-vel-scale 5` 是米、米/秒归一化尺度。`--motion-max-dt 0.2` 屏蔽异常间隔；当前原始帧约 0.05 s，使用实际 time 字段。数据若降采样，显式调整此参数。

几何项用量测 std 白化，运动项用上述固定单位尺度；没有在线训练的尺度分母，也没有可学习不确定性参数。0.05/0.02 是探索起点，不能保证最优。先看分项数值和验证指标，再决定调整。

## 5. 数学目标及掩码

`L = Lcls + Lpos + 0.25*Lvel + λgeo*Lgeo + λmotion*Lmotion`

- Lpos/Lvel 完整保留原代码：误差先除以 10，Smooth L1 后对三轴求和，再对真实候选平均。关闭物理权重时，单卡监督目标与原函数一致。
- Lgeo：由预测 xyz、v 和基站位置计算 range/azimuth/elevation/vr，对量测标准差白化，Smooth L1 后对有效候选及 4 个分量平均。方位角周期差、vr 的 2*vmax 周期差均已实现。
- 不对鬼影和杂波使用直接路径公式；距离接近 0 或方位角奇异的竖直视线不参与几何项。量测 std 有下限，避免除零。
- Lmotion：位置误差 `p_t-p_prev-dt*v_prev` 与速度差分别除以指定尺度，对有效边及 6 个分量平均。恒速是弱约束；强机动时应降低权重、观察滞后。
- 物理项的预测状态保留梯度；候选匹配在 no_grad 中，仅影响边选择。
- 空支持项返回与预测关联的零损失。训练日志的 null 表示无有效支持，不等于 loss=0 的良好约束。
- warm-up 使用全局训练步数：默认第一步物理权重为 0，经过 2 个微调 epoch 的步数后达到目标值。可以用 `--motion-start-epoch 2` 延后运动项，但对照需明确记录。

## 6. 中断后继续：使用 --resume

下面与 B 的参数一致，只将初始化参数替换成 resume：

```bash
python train_physics.py --manifest data/manifest.json --resume runs/pg_B_geometry/last.pt --model pg --init-weights model --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 0 --device cuda --lr 3e-5 --lambda-geo 0.05 --lambda-motion 0 --warmup-epochs 2 --out runs/pg_B_geometry
```

区别：
- `--init-checkpoint`：新微调阶段，加载 model/EMA 权重，**不恢复旧 Adam 动量和旧余弦末端学习率**。
- `--resume`：仅接受本补丁的 checkpoint；恢复 model、EMA、optimizer、scheduler、global_step、各 rank 的 Python/Torch CPU/CUDA RNG、日志与最佳指标。
- 本版在 epoch 边界恢复，不支持精确 batch 中断恢复。中断发生在半轮时，从最后保存的完整 epoch 重新开始该未完成轮。
- resume 的总 epochs、种子、world size、batch size、步数限制、物理参数、数据索引哈希等必须一致。workers 和输出位置可改。不能把 epochs 从 10 改成 20 后冒充同一调度的精确恢复；延长训练请以新阶段初始化并记录预算。
- `--stop-after-epoch 1 --epochs 10` 可用于有计划地暂停；后续 resume 保持 epochs=10，去掉 stop 参数。

原第 5 轮 checkpoint 缺少完整 scheduler/RNG 状态，因此只能作为微调初始化，不能用本补丁的 --resume 冒充精确恢复。

## 7. 多卡与数据读取

Linux/WSL2 三卡示例；A/B/C/D 都使用相同 world size 和每卡 batch size：

```bash
torchrun --standalone --nproc-per-node=3 train_physics.py --manifest data/manifest.json --init-checkpoint runs/pg/last.pt --model pg --window 16 --stride 8 --epochs 10 --batch-size 4 --workers 2 --device cuda --lr 3e-5 --lambda-geo 0.05 --lambda-motion 0.02 --out runs/pg_D_both_ddp
```

batch-size 是每卡值，3 卡×4=全局12。Windows 原生使用单卡或改为 Linux/WSL2 NCCL 环境。DataLoader worker 只读 CPU 张量；MD FFT 和物理计算在主进程设备执行。不同 rank 有效候选/边数不同，loss 使用全局计数与 DDP 梯度平均补偿，避免“各卡均值再平均”的偏差。训练 DistributedSampler 可能填充少量重复窗口，验证使用不填充的分片采样器。

本入口消费一个固定 manifest 快照，**不在训练期间自动刷新生产者的新增分片**；原生成脚本及原 `train.py --follow` 继续保留。要研究持续增量数据，应另设数据版本和实验协议。本补丁支持原内存 Dataset、PT、HDF5 读取接口；命令行微调以 manifest 为入口，不要求改写 HDF5。

数值计算使用 float32，未启用 AMP，避免角度和白化损失在最初验证阶段发生精度问题；后续 AMP 应单独验证。

## 8. 输出和可视化

每个目录输出 `initial_validation.json`、`run_config.json`、`training_log.json`、`last.pt`、有符合条件模型时的 `best_position.pt`。

best_position 在 raw/EMA 中选择满足 `--min-recall` 的、验证集全部真实候选位置 RMSE 最小者，checkpoint 中记录 selected_weights。默认 min-recall=0 不额外限制；建议根据原验证集表现预先设定可接受阈值。若没有候选达到阈值，可能没有 best_position，仍保存 last。

```bash
python plot_physics.py --runs A=runs/pg_A_supervised B=runs/pg_B_geometry C=runs/pg_C_motion D=runs/pg_D_both --weights ema --out runs/physics_comparison
```

输出两组折线图，每组均有 PNG/PDF：
- `metrics_lines`：全部真实候选位置/速度 RMSE、网格 IoU、召回、分类正确候选位置 RMSE、平均位置修正幅度。
- `physics_lines`：几何/运动/位置分项 loss、物理权重、裁剪前总梯度范数、学习率。

可另用 `--weights raw` 比较 raw，使用不同输出目录。图上起点来自相同初始化验证结果；训练后的 raw/EMA 曲线应分别查看。

训练日志还报告验证集混淆矩阵、条件 RMSE、有效支持数、速度输出接近 ±40 的比例，以及对应监督标签超出 ±40 的比例。可用评价入口的 `--split train` 进一步审计训练集。所有新状态误差仍是候选级指标，**没有冒充目标级 AP、GOSPA、IDF1/MOTA**。原轨迹/RD/场景可视化工具继续兼容同结构 checkpoint，但旧工具固定读取 EMA；若需要查看新选定的 raw 权重，请使用新评价入口或明确修改旧工具的权重选择。

配置冻结后才运行测试集：

```bash
python evaluate_physics.py --manifest data/manifest.json --checkpoint runs/pg_D_both/best_position.pt --split test --weights auto --stride 8 --batch-size 4 --workers 2 --device cuda --out runs/pg_D_both/test_metrics.json
```

## 9. 重要边界与下一步

1. 原位置头已经是 `p_obs + 30*tanh(delta)`，本补丁完整保留其已学权重，未把它误当绝对坐标回归，也未将它重置为零。
2. 原速度头每轴 `40*tanh` 的硬范围也保留。若 truth_velocity_over_40_axis_fraction > 0，这部分误差不能只靠加 loss 解决；应另设速度头可表示性消融，再做 EKF 残差版本，不要悄悄改掉本轮对照。
3. 几何损失可能拉回有噪声量测；运动损失可能在转弯处滞后。若物理 loss 降、真实定位反而变差，优先减小权重并检查匹配，不要把物理一致性当作准确性的充分证据。
4. 5 轮模型性能和本补丁的小规模流程验证都不能证明完整方案有效。正式实验需要同初始化、同训练预算、多个随机种子，并保留原三基线结果。
5. 本补丁只新增文件。Dataset 实现与生成器指纹不变，无需迁移 plan.json，无需重新生成原 80 万帧。任何压力测试数据应另建版本。

完整验证范围见 `VALIDATION_PHYSICS.md`。
