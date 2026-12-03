# PyTorch 2.7 适配验证记录

执行环境：Python 3.12.14、Linux x86_64、PyTorch 2.7.0+cpu、h5py 3.16.0。无 CUDA 设备；不代表已在 RTX PRO 6000 上实测。

## 已验证

| 项目 | 结果 |
|---|---|
| FFT/IFFT、复数 STFT、Transformer 反向、scatter_reduce | 通过，见 examples/torch27_environment_cpu.json |
| IF 内存数据→统一 Dataset→微多普勒→三个基线 | 通过，见 examples/torch27_smoke_cpu.json |
| 两个神经网络 loss.backward、全部梯度有限、optimizer.step | 通过 |
| 单元与集成检查 | 19 项：18 通过，1 项 CUDA 因无硬件跳过；见 examples/test_results.txt |
| 核心生成源码保留 | config/scene/radar/tensor_utils/generate 五文件 SHA-256 与原版一致 |
| 旧计划兼容迁移 | 仅替换源码指纹；jobs、随机种子、config、split 完全保留，原计划先备份 |
| 原 HDF5/PT/内存后端及跨分片窗口 | 通过原测试 |
| DBSCAN 密度核心/边界/噪声 | 通过新增测试 |
| 无标签 STFT 侧带区分及缺失 MD 中性处理 | 通过新增测试 |
| 候选槽位打乱后的观测历史匹配 | 通过新增测试 |
| 删除 sigma 分支/不确定性损失、单向 LSTM | 通过新增测试 |

## 端到端短程运行

生成命令：

```bash
python generate_torch.py plan --out /tmp/adapt_if_data --levels S1 --layouts 3 --frames 8 --backend h5 --mode if --range-bins 64 --chirps 32 --max-paths 3 --bs 3 --targets 2
python generate_torch.py run --out /tmp/adapt_if_data --device cpu --frame-chunk 2 --shard-frames 5 --threads 2
```

配置哈希 `1270f07e68cbe1d2`。12 个 episode、96 帧，3 个布局分别归 train/val/test，四类轨迹均覆盖。三布局只是开发样例；正式 20 布局仍为 70/15/15。

两个模型分别使用同一 manifest，window=4、stride=4、batch_size=2、1 epoch、2 个训练 step、2 个验证 batch、workers=0。CNN 训练均值 loss 为 2.1915688515，感知网络为 2.2843494415。随后分别重新加载保存的 EMA checkpoint，在 test split 完成统一评价；传统基线读取同一 test split。

文件：

- `examples/torch27_cnn_training_log.json`
- `examples/torch27_pg_training_log.json`
- `examples/torch27_cnn_metrics.json`
- `examples/torch27_pg_metrics.json`
- `examples/torch27_traditional_metrics.json`

这只是运行连通性验证，**不是性能对比实验**。两个网络仅训练 2 step，test F1 为 0，不能据此比较算法优劣；传统方法在此小样本上的较高分数同样不能推广。网格背景占比极高，不能用接近 1 的 binary_grid_accuracy 替代前景 F1/IoU。包中不提供可用于部署的训练权重。

## 多进程检查限制

已尝试 `--workers 2`，此执行容器拒绝 PyTorch 跨进程张量共享所需的 socket 创建，报 `PermissionError: [Errno 1] Operation not permitted`，因此未完成多进程验证。`workers=0` 的完整流程通过。保留原来的 spawn 工人、独立 HDF5 句柄和预取实现；需在你的普通本地环境验证 workers>0 与 DDP，不把容器限制表述成已通过。

## 本机尚需验证

CUDA FFT、显卡架构兼容、显存峰值以及 NCCL 多 GPU 训练无法在当前 CPU 环境验证。运行：

```bash
python check_environment.py --device cuda --strict --out environment_gpu.json
python smoke_test.py --device cuda --strict --out smoke_gpu.json
```

多卡需要实际可用的多 GPU 与 NCCL 环境；Windows 原生 CUDA 单卡可以使用，多卡 runner 请在 Linux/WSL2 执行。本次不保证不同设备的浮点输出逐位一致。

## 原实现边界保留

生成器仍是有限反射路径、简化旋翼调制与合成测角观测；并非完整 8×8 阵列射线电磁仿真。MD 来自保存的复 RD 距离门，不能宣称原始高分辨慢时间 IQ 或精确 RPM。传统跟踪器每个窗口重新初始化；评估为候选点/各站真假网格，不是完整轨迹 ID 或 MOTA/AP 基准。详见 README 与 docs/README_original.md。
