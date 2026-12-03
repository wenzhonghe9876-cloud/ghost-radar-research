# 验证记录

日期：2026-09-16。运行环境：Python 3.12，PyTorch 2.14.0+cpu，h5py 3.16.0。

## 已完成

- 单元/接口检查：11 项中 10 项通过，1 项 CUDA 检查因无 GPU 跳过。原始输出见 `examples/test_results.txt`。
- S0—S4 均生成有限值 tensor；无效观测以 mask 标记，padding 不当作真实零坐标。
- 一整批与拆分 frame chunks 生成的结果一致（同一 CPU 环境与配置）。
- 有限地面反射、路径距离与相对雷达功率检查通过。
- 真实 IF + torch FFT 的单路径距离/速度峰值检查通过。
- 同一 raw tensors 分别经内存、PT 和 HDF5 后端读取，字段逐一相同；跨 shard 历史窗口读取通过。
- 不同基站/目标/候选数量的 collate、mask 与稀疏网格字段重建通过。
- CNN 与 PG 结构原型均完成有真目标监督的前向/反向，所有参数梯度有限。
- 修改 targets 不改变网络输入或同输入的推理结果。
- Hungarian 小例与 EKF Jacobian 自动微分对照通过。
- 同布局的所有 episode 归属同一 split，四类轨迹覆盖与单独 calibration 分组通过。
- 包内最终样例：12 个 episode、96 帧、S1、3 个布局，HDF5，每 episode 两个 shard；生成源码指纹与当前代码相符。
- 在包内样例上，CNN 与 PG 原型分别完成 2 个 optimizer steps、EMA 更新、验证和权重保存；PG 同时走通 `--follow` 快照入口。对应日志位于 `examples/*training_log.json`。
- 传统方法以及重载 checkpoint 的 CNN 走通统一评价入口。结果位于 `examples/*smoke_metrics.json`。
- 开发期间用 `torch.distributed.run` 的两个 CPU 进程分工完成 24 个 episode（288 帧）并合并，验证了生成任务无重复分配。生成进程不调用分布式梯度通信。

## 未完成 / 环境限制

- 本环境无 CUDA；未实测 GPU FFT、GPU 几何或 GPU 训练吞吐，CUDA 测试被显式跳过。
- DataLoader `num_workers=2` 的 CPU tensor IPC 在本环境触发 `PermissionError: Operation not permitted`，因此改用 workers=0 完成训练闭环。没有声称多工人读写已实测通过。
- CPU DDP 的 Gloo 通信被环境禁止创建所需 socket，初始化失败；未验证 NCCL 多卡训练。DDP、spawn、sampler 与归约代码及运行命令已提供，需在常规训练机验证。
- `--follow` 已对完成的数据目录运行，但未做长时间“独立生成 GPU + 独立训练 GPU”并发压力测试。
- 未实际生成 20 万/80 万帧；未测大规模 IO 饱和、长期显存、跨平台数值完全一致或崩溃恢复压力。
- 未做真实雷达数据、8×8 阵列、实际 CFAR/测角链路验证。

## 如何解读附带结果

训练仅两步，用于证明工程能执行、梯度可计算、权重可保存/加载。PG 的早期 F1 可以为 0，CNN 的网格 F1 也很低，这是未充分训练状态，不是研究结论。没有删掉这些不利结果。

传统法样例的小范围指标也不能代表 S0—S4 全场景能力。不要比较这些 smoke 数值来断言哪种方法更优，更不能声称达到原手册的 AP、GSR、ECE 或 15 ms 目标。

按 README 在目标 GPU 机器重新运行 CUDA 单测、workers=2 的小样例、两卡训练检查，然后再启动研究规模数据生成。
