# 实验进展建议与下一阶段路线（2026-12-03）

## 0. 已知事实与未证实假设

### 有历史观察、但需原始记录复核
- V10 三基线图显示 CNN/PG 分类指标接近饱和，定位性能弱于传统定位；CNN/PG 条件位置 RMSE 约 2.8 m、2 m 网格 IoU 约 0.12，为图上近似值，不是 metrics.csv 精确值。
- PG 训练损失下降，但验证定位改善有限。
- CNN 曲线记录点较少，不能据此推断稳定收敛趋势。

### 尚未验证
- EKFResidualNet 是否能改善位置/速度估计。
- 固定定位权重 2 是否优于 1。
- epoch 级反馈动态权重是否优于固定权重。
- 传统算法异常时 CNN 分类复核是否有正净收益。
- “分类头抢占训练收益”不是既定结论；必须用共享层梯度与控制实验检验。

## 1. Gate 0：正式 V10 可复现性审计（优先级 P0）

收集并锁定：正式 `manifest.json`、CNN 初始化 checkpoint、V10 启动脚本/完整命令、training log、`metrics.csv`、数据预处理配置、MD cache 版本与哈希。核对：

- episode split、样本计数、数据源版本、manifest/config hash；
- checkpoint 的架构 revision、`model` vs `ema_model`、预训练 epoch、window/stride；
- 评价候选集合、真假标签定义、mask 规则、网格原点/分辨率/坐标轴；
- 是否使用相同 MD 缓存、是否把缓存构建时间计入成本；
- V10 三基线的 RMSE 是全真候选还是仅正确分类候选。

任何一项无法核对，先标记为 protocol mismatch，不开始正式比较。

## 2. Gate 1：逐样本定位监督与锚点审计（优先级 P0）

先抽查 20–50 个正样本，随后全量生成 sample-level audit CSV。字段至少包括 episode/frame/station/point index、target ID、label、point_mask/label_mask/bs_mask、点云锚点 XYZ、标签 XYZ、预测 XYZ、坐标单位/轴定义、时间戳、SNR、距离、多径强度、匹配状态。

必须同时算：

1. 原始点云锚点 RMSE；
2. 网络修正后全真候选 RMSE；
3. 网络相对锚点的逐样本误差改善量；
4. 标签与候选匹配/时间对齐错误率；
5. 按距离、SNR、多径强度、站点、目标类别分组的误差分布。

建议优先查坐标单位、局部/全局坐标变换、标签帧对齐、目标 ID 匹配、padding mask、空候选窗口、点云锚点的生成来源。若锚点本身已接近 2.8 m，则与“网络完全没学到定位”是不同结论。

## 3. Gate 2：A0/A1/D 权重对照（优先级 P1）

### 实验臂
- B0：继承 checkpoint，不继续训练。
- A0：定位损失权重 1。
- A1：定位损失权重 2。
- D：epoch 级验证反馈权重，范围 1–4。

所有训练臂从完全相同的 checkpoint、优化器初态策略、数据顺序/随机种子、训练预算与协议开始。建议先 2–3 epoch smoke/短试；短试仅作淘汰，不作为最终性能结论。正式比较使用至少 3 个种子（如 42/43/44），报告均值、标准差及配对差值。

### 需要先统一的实现细节
- 当前训练入口的 checkpoint 选择条件对 `original` 与其他 policy 不完全相同：`original` 分支绕过 `policy.qualified(m)`，而 feedback/fixed2/fixed4 受其分类保护线约束。正式比较前应为 A0/A1/D 统一 checkpoint qualification rule，并记录实际选中 `model` 或 `ema_model`。
- `PositionWeightPolicy` 使用 EMA 验证指标调度下一轮权重；调度是 epoch-boundary feedback，不是逐样本动态权重，也不是 GradNorm。
- 固定组的分类保护线、best checkpoint 规则、早停规则必须与 D 完全一致。
- 对每组保存 initial validation、training log、last/best checkpoint、wall clock、manifest/checkpoint/config hash。

### 指标
主指标：全真候选 position RMSE。保护指标：Recall/F1 相对 B0 不下降超过预设容忍度（当前原型为 0.005，正式实验前需冻结）。附加指标：条件 RMSE、2 m occupancy IoU、velocity RMSE、P50/P90/P95、分组 RMSE、训练/验证墙钟、推理墙钟。

## 4. Gate 3：确认“任务梯度竞争”而非猜测（优先级 P1）

在相同 checkpoint、相同 minibatch 上分别反传分类、位置、速度损失，记录共享层（建议最后一个 shared encoder block）的梯度 L2 norm、两两 cosine similarity、梯度方向冲突比例，以及各头独立损失的下降趋势。至少重复多个 batch/seed。

解释规则：
- 只有分类梯度范数更大，不足以证明它“抢占收益”；还需梯度方向冲突、定位损失响应和干预实验支持。
- 若分类/位置梯度经常负 cosine，才有依据进一步评估 PCGrad 或多目标优化。
- 若梯度方向大体一致但位置误差不降，优先回查标签/锚点、损失定义、输出范围与模型容量。

不要第一时间引入复杂多任务算法。先完成可解释的基线诊断。

## 5. Gate 4：传统算法异常片段 CNN 复核（独立路线，优先级 P1）

在同一 validation 候选上离线导出传统分类、CNN 分类、GT、EKF innovation/NIS、关联代价、是否成功匹配、轨迹跳变、定位误差、置信度及耗时。统计：

- traditional wrong → CNN correct（净纠错）；
- traditional correct → CNN wrong（新增错误）；
- 按异常类型拆分：分类异常、关联异常、纯定位异常、混合异常；
- 触发率、覆盖率、Recall/F1、净纠错数、端到端延迟。

对照 T0 原传统算法、T1 全量 CNN 分类替换、T2 异常门控 CNN 复核、T3 带置信度保护的门控复核。CNN 复核只更改类别决策，定位仍使用传统 EKF 匹配位置或既定回退位置。阈值只在 validation 选择；test 只评估一次。触发条件只能使用推理时可观测量，不得使用 GT 或真实定位误差。

如果异常主要是 EKF 关联错配或位置跳变，单纯 CNN 分类复核不能修复位置，应另立定位/关联实验。

## 6. 统一报告与墙钟口径

每个实验都记录：硬件/GPU 型号、CUDA/PyTorch 版本、commit hash、manifest/config/checkpoint SHA256、seed、训练 epoch/step、训练秒数、验证秒数、缓存构建秒数、推理秒数、batch size、候选吞吐量。报告：

| Arm | All-true RMSE | Conditional RMSE | Recall | F1 | 2 m IoU | Velocity RMSE | Train s | Inference s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | TBD | TBD | TBD | TBD | TBD | TBD | — | TBD |
| A0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| A1 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| D | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

不要把验证集最优值当测试结果，不要把多 seed 中最好的单次运行当主结果。

## 7. 有依据的后续研究建议

1. **先把数据与锚点基线做透。** 当前模型是点云锚点加有界残差，定位瓶颈很可能需要先判断锚点误差下限、残差范围是否饱和、标签与 mask 是否对齐。先做“直接输出锚点”“仅定位头”“冻结共享层/解冻共享层”诊断。
2. **再做简单权重对照。** A0/A1 是必要的低成本实验；D 只是候选调度策略。只有当固定权重结果显示定位与分类确有 trade-off，再考虑 GradNorm、uncertainty weighting 或 Pareto/MGDA。它们是方法候选，不是本任务必然有效的方案。
3. **把异常复核定位为决策层融合。** 先证明 CNN 在传统错误片段有净纠错，再讨论门控部署。分类净收益和定位收益必须分开。
4. **EKF 残差网络暂缓。** 只有在传统 EKF 的残差/创新统计和匹配状态已经导出，且能建立清晰的先验基线后，才单独开展 EKF prior + residual 学习实验。
5. **Sim-to-Real 作为后续阶段。** 当前首先完成同域、同协议的内部有效性验证；随后再按场景/环境划分留出域外测试，避免随机窗口拆分造成场景泄漏。

## 8. 当前仓库状态

代码来源是 2026-12-03 交接 ZIP；不是正式 V10 运行目录。仓库中示例数据、示例 metrics 和 smoke 日志仅供接口/流程测试。尚无正式 V10 权重、manifest、原始日志或真实 GPU 训练结果。
