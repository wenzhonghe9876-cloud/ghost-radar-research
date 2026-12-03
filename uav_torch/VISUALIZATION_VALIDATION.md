# 可视化增补版验证

- CPU 环境：PyTorch 2.7.0+cpu，Python 3.12，matplotlib、h5py。
- 22 项单元/集成检查：21 通过，1 项 CUDA 检查因无 GPU 跳过，详见 `examples/visualization_test_results.txt`。
- 原数据生成、统一 Dataset、三个模型及共用模块、训练/评价等 15 个文件与上一交付 ZIP 逐字节一致；对应 SHA-256 在 `examples/visualization_demo/unchanged_code_hashes.json`。
- IF 集成样例：S0/S1/S2，每级 3 个布局、每布局 4 类轨迹、每 episode 12 帧，共 432 帧；bs=3、targets=2、H=64、W=32、max_paths=3。
- 两个网络分别短程训练 4 epoch，每 epoch 3 step；验证每 epoch 3 batch。测试采用 window=4、stride=1，三模型完整评价相同 108 个窗口。
- 只导出 episode 20 的 9 个当前帧用于图片；三模型整体/分组指标仍使用全部 108 个窗口。每个分组轴累计窗口数和候选数量与整体一致。
- 与未修改的 evaluate.py 比较：传统基线分类/网格计数完全一致，位置与速度 RMSE 差异均小于 1e-6。CPU 线程数 2 与 4 的 float32 归约/线性代数结果可有微小差异。详见 `reference_metrics_check.json`。
- 已生成并检查 11 张 PNG，以及对应 11 个 PDF；包含六类图、单条件点图、无匹配时误差缺失标注、谱图色标和只读重绘流程。
- 没有实测 RTX PRO 6000，也没有新增多卡可视化验证。可视化 runner 为单设备入口，不作为 DDP 训练入口。

## 打开样例

双击 `examples/visualization_demo/figures/index.html`，所有图片均为相对路径、本地打开即可；不需要服务器或联网。

**这些图只是程序流程样例，不是基线性能结论。两个网络只训练了 12 step，其 argmax 没有正确识别真目标，因此相关 RMSE/CDF/估计轨迹缺失。没有人为补造结果。**

展示帧为 episode 20、frame_id=3、station=1；选择该站是为了同一帧中同时展示可观测的真实和鬼影微多普勒样本。整体指标没有挑选帧或基站。此次 W=32 只有一个 STFT 窗，图标题明确标注 1 STFT window；重采样显示不能解释为真实的 8 个独立时间观测。

## 重绘已附张量

```bash
python visualize.py plot --report examples/visualization_demo/comparison.json --cnn-log examples/visualization_demo/cnn_training_log.json --pg-log examples/visualization_demo/pg_training_log.json --station 1 --frame-index 0 --tag "SMOKE TEST - NOT A BENCHMARK"
```

不需要原训练权重和完整 432 帧数据即可重绘，包内附所需指标、日志和 9 个导出帧。

## 从头复现开发检查

```bash
python generate_torch.py plan --out data/viz_check --levels S0 S1 S2 --layouts 3 --frames 12 --mode if --backend h5 --range-bins 64 --chirps 32 --max-paths 3 --bs 3 --targets 2
python generate_torch.py run --out data/viz_check --device cpu --frame-chunk 2 --shard-frames 12 --threads 2
python train.py --manifest data/viz_check/manifest.json --model cnn --window 4 --stride 1 --epochs 4 --steps-per-epoch 3 --val-batches 3 --batch-size 2 --workers 0 --device cpu --out runs/viz_check_cnn
python train.py --manifest data/viz_check/manifest.json --model pg --window 4 --stride 1 --epochs 4 --steps-per-epoch 3 --val-batches 3 --batch-size 2 --workers 0 --device cpu --out runs/viz_check_pg
python visualize.py run --manifest data/viz_check/manifest.json --cnn-checkpoint runs/viz_check_cnn/last.pt --pg-checkpoint runs/viz_check_pg/last.pt --cnn-log runs/viz_check_cnn/training_log.json --pg-log runs/viz_check_pg/training_log.json --window 4 --stride 1 --device cpu --workers 0 --batch-size 2 --episode 20 --export-frames 9 --station 1 --tag "SMOKE TEST - NOT A BENCHMARK" --out results/viz_check
```

不同设备可能存在浮点差异，不要求 CPU 与 CUDA 逐位一致。正式训练使用原大规模数据和预算，勿把开发检查的 --steps-per-epoch/--val-batches 限制带入论文实验。
