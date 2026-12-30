# V11.5.3 多雷达定位小样本复核

在 Linux、Python 3.12.16、CPU 单线程算子环境运行。在独立目录执行，脚本会更新同名缓存和结果。仅加载自行生成或可信的 pickle。无需外部权重、服务器路径或原始全量数据。

```bash
cd experiments/v1153
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scipy==1.17.0 h5py==3.16.0 matplotlib==3.10.8
bash run53.sh
python contrasts53.py
```

本目录独立于仓库旧训练入口。run53.sh 依次生成点云与 EKF 回放、缓存独立前端特征、训练多窗口和残差网络、校准门控、运行测试、核对流式输出并绘图。压缩包附本次模型和缓存，可直接从 python suite53.py、python check53.py、python plot53.py、python contrasts53.py 复评。Git 只保存源码和小型结果表。不同机器计时会变化。

## 数据与边界

prepare53.py 使用 514050、614050、1552050 分别生成训练 100×48 帧、验证 30×48 帧和测试 50×64 帧。每组在 direct、ground、wall、building、mixed 五种场景等量选取，20 Hz。测试沿用 V1152 的 final 集，属于回归比较，不能当成全新盲测。生成时跳过 RD 渲染，仅取带噪点云前七个观测字段、掩码与站址。角度为仿真测量。未跑 33000 条 IF 数据，未启用 PG、微多普勒或 PPO。真值只供制备监督标签、选模和评估。

## 对照设计

- B1 固定 DBSCAN、匈牙利关联和 EKF。B2 仅把固定测量标准差从 (0.6,0.03,0.03,1.2) 改成 (0.16,0.00872665,0.00872665,0.25)，单位 m、rad、rad、m/s。B2 为敏感性对照，未做最优调参。
- B3 岭回归、B4 GRU、B5 CNN+LSTM、B6 双尺度 CNN+LSTM 都修正 B1 的三轴位置，不反馈至滤波器，轨迹集合共享。输入为历史位置预测差、速度变化和速度。B3～B5 用 10 帧，B6 用 4/16 帧及有效位。神经残差以 seed 53 训练 16 轮，按验证 RMSE 选权重。
- B7 不依赖 B1。继承 V1152 的 front50 训练特征、front51 拆分前端推理、多窗口 MLP 和连续性处理。训练三个种子，按旧方案固定使用 mix50.pt。它不属于 CNN+LSTM。
- Mean 与 Gate 保留 B7 航迹，按 2 m 匈牙利匹配 B1，未配对保留 B7。Mean 等权平均。Gate 用三轴绝对分歧、总距离、B7 可靠度和 EKF 速度模长，经 6→12→1 网络给 EKF 分配权重。验证集兼作门控校准集，未用测试真值训练。可靠度为匹配概率代理，尚未直接建模镜像几何。Gate 是实验原型。

## 指标与解读

scores53.csv 汇总所有帧，episodes53.csv 按序列，frames53.csv 按帧索引跨 50 条序列汇总，V1153.png 显示三组折线。位置 RMSE 用 2 m 内一对一匹配，零匹配留空。F1 同时计算漏检与误报。RMS GOSPA 为逐帧平方代价均值开方，p=2、c=5 m、α=2。IDSW 仅计连续匹配帧的 ID 变化。jerk_med 对连续四帧同轨三阶差分除以 0.05³ 后取模，再取序列内及跨序列中位数，受测量噪声影响，不等于真实飞行动力学。

paired53.csv 和 contrasts53.csv 按共同匹配真值比较 RMSE，负数表示行方法误差较低。changed 为位置差大于 1e-6 m 的数量。按完整序列配对重采样 5000 次取 95% 区间，未校正多重比较，未覆盖训练种子差异。B5 相对 B1 的 6634 个共同匹配位置均改变，区间低于零。B5 相对 B2、B3、B6 的区间均跨零。匹配子集不同可导致总体和共同目标排序不同。

latency53.csv 对每种环境首条序列共 320 帧计时，含冷启动，不含磁盘、仿真与 RD。B5 计 EKF 与残差前向及有限性检查，Gate 计两路串行和融合。check53.py 同时复核 EKF 位置和独立前端特征与缓存一致。B7 本轮 RMSE 最低。Gate 未超越 B7，串行 P95 超过 50 ms。后续应另设未见长序列和独立门控校准集，核验实际 IF 数据与部署硬件，避免在 final 反复选模。
