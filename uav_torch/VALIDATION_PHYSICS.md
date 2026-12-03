# 物理微调补丁验证记录

验证日期：2026-09-28。基准代码：torch27-md-v1。本记录区分已完成验证和环境限制，不将流程演示当作模型性能证据。

## 已完成

环境：Python 3.12、PyTorch 2.7.1+cpu、h5py 3.16.0、matplotlib 3.11.2。GPU 不可用。

1. **10 项针对性单元测试通过**：
   - 保留原监督目标的数值一致性；
   - 原 Dataset 输入/末帧标签不变，前一帧标签读取正确；
   - 无噪声几何量测一致性与 Doppler 周期折叠；
   - 空掩码/填充位置的有限梯度，以及几何损失有实际梯度；
   - 打乱候选槽位后仍按观测关联；
   - 错误真值 ID 只用于拒绝监督边，不改变关联结果；
   - 修改末帧不影响前一前缀输出；
   - PG 与 CNN 两种原架构的双前缀反向传播；
   - 权重 warm-up；
   - 不均衡有效样本数的全局均值梯度公式，模拟两个 rank 的计数归约（**不是实机 DDP 测试**）。
2. **端到端单进程 CPU 微调**：从原 train.py 产生的小样本 checkpoint 启动新脚本，完成两个微调 epoch，每轮两个训练 batch、一个验证 batch。几何与运动项都有非零有效支持数，保存 last 和 best_position。
3. **epoch 边界恢复一致性**：相同参数下，连续训练两轮与第一轮后保存/恢复再训练一轮比较，model 与 EMA 的最大绝对差均为 0；训练日志、scheduler 状态一致，global_step 均为 4。
4. **新评价 CLI**：加载 best_position，按照 selected_weights 评价，输出旧指标与全部真实候选误差、物理分项、速度范围诊断等。
5. **折线输出**：真实演示日志能生成 metrics_lines 与 physics_lines 的 PNG/PDF，已检查排版。没有有效样本的指标显示 No valid samples，不用零代替缺失值。
6. **原代码完整性**：原生成器、Dataset、网络和训练入口的 SHA-256 与补丁基准一致；补丁仅新增文件，没有写入任何原数据分片。

## 尚未完成的环境验证

- DataLoader workers=2 已尝试，但当前执行环境禁止进程间 socket/文件描述符共享，报 `PermissionError: Operation not permitted`。因此仅确认 workers=0 端到端可运行，不能宣称已通过多 worker 实测。
- 两进程 Gloo DDP 已尝试，当前环境在进程组初始化处报 `Operation not permitted`，没有进入分布式训练。保留 torchrun 接口和全局有效计数处理；真实 CPU DDP、CUDA/NCCL 多卡吞吐与数值需在用户机器验证。
- 未在用户的 80 万帧数据、第 5 轮真实 checkpoint 或 RTX GPU 上运行。上述流程验证使用项目附带的 IF 小样本数据和临时训练权重，不是用户模型的精度报告。

在支持进程通信的机器上，可先运行：

```bash
torchrun --standalone --nproc-per-node=2 tests/ddp_physics_check.py
```

再对 README 中训练命令添加 `--workers 2`，从少量 batch 检查开始；Linux/WSL2 GPU 使用 NCCL。

## 范围说明

本补丁实现原架构物理损失微调。未实现完整可微 EKF、EKF 状态残差新网络、功率/RCS 损失、自适应权重、AMP、目标级 AP/MOTA 或完整生产者 follow 流水线。旧架构速度每轴 ±40 m/s 的限制保留，并新增可见的诊断指标。原基线和数据生成流程不受影响。
