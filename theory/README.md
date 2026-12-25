# 多站毫米波雷达的镜像与可辨识性

从 v1141-thesis 的 174d6a7 派生。两个专题分支从同一基础提交分出，汇总后在 theory/base 可一起运行。仅依赖 Python 3 和 NumPy，无需下载雷达数据。

| 专题 | 阅读与复算 |
|---|---|
| [theory/mirror](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/blob/theory/mirror/theory/mirror.md) | 单站镜像、四路径、运动不变量。运行 python theory/check_mirror.py |
| [theory/model](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/blob/theory/model/theory/model.md) | 多站共同虚像、遮挡、统计判别边界。运行 python theory/check_model.py |

geometry.py 约定距离用 m，远离雷达为正，速度用 m/s，到达方向用从站指向来波源的单位向量。代码只验证几何，未修改数据生成器。默认无遮挡，遮挡由调用者提供。忽略绕射、散射、天线方向图与检测门限。

## 依据与边界

1. [The Radar Ghost Dataset (2024), 第 3 页与图 1](https://arxiv.org/pdf/2404.01437#page=3) 提供汽车雷达多次反射及标注实例。该文按含目标的反射次数计阶，三次反射也可能涉及不同墙面。
2. [MathWorks, Simulate Radar Ghosts Due to Multipath Return](https://www.mathworks.com/help/radar/ug/simulate-radar-ghosts-due-to-multipath-return.html) 的 Two-Bounce Paths 和 Three-Bounce Path 区分接收方向，说明双侧同墙反射形成镜像及遮挡情形。用作几何核对。
3. [Zheng 等, Detection of Ghost Targets for Automotive Radar in the Presence of Multipath](https://arxiv.org/abs/2309.13585) 讨论发射与到达方向不一致的可检测性。单边反射可以利用该线索，互易同墙 RR 可缺少这种差异。

以上是机理依据。三维推导、构造反例和判别界限是本文在明确假设下的分析，不能当作无人机实测结果。文献未给出本项目困难样本的发生率。

## 仓库映射

uav_torch/scene_torch.py 的 images 做逐面仿射反射，geometry 反向求交，检查有限面和同侧条件，以镜像速度投影计算径向速度。radar_torch.py 的 generate_chunk 使用两倍等效距离及加噪的路径级候选，检测为概率采样。现有实现的这些字段与对称路径对应。新增 paths 独立展示单边与双边组合，不代表旧数据已逐条模拟四路径或从 RD 峰值反演点云。path_id、反射面真值和目标 ID 只用于离线核验。
