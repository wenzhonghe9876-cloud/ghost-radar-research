# Ghost Radar V11｜Linux 服务器实验手册与数据建模说明

2026-12-14 · S0 环境核验与 E1 静止直达 · 首次执行按 1–5 节顺序操作。命令使用 Bash，同一终端内运行。所有数值均为理论预期，未取得实验室服务器实测结果。

[仓库入口](https://github.com/wenzhonghe9876-cloud/ghost-radar-research) · [V11 工作分支](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/tree/v11-rebuild) · [本手册对应脚本](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/blob/8c1e46af221767d0e26c051550cee799d9fadd34/v11/e1_direct.py) · [原始 E1](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/commit/f101e0b4bdad6ecc44acccfceb4062de9e60afd4) · [旧版生成逻辑](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/blob/7ec33ad9fa81d4f2b4573ea83e9478d1a593abe5/uav_torch/radar_torch.py)

**本轮交付范围**  生成一帧可复算的标准信号和报告。64 个 chirp 属于同一帧，不能当作 64 个独立训练样本。尚未生成 V11 训练集。无墙、无鬼影、无噪声、无旋翼调制、无阵列测角。保留 V10 资产，所有输出写到仓库外。

## 1. 登录服务器并核对环境

在实验室服务器终端执行。若使用作业调度系统，请在允许执行 CPU 任务的节点运行。无需管理员权限或 GPU。

```bash
hostname
pwd
git --version
python3 --version
df -h "$HOME"
```

依次确认机器、当前位置、Git、Python 和主目录可用空间。脚本需要 Python ≥ 3.8 和兼容的 NumPy。共享终端输出前隐藏主机名和个人路径。

## 2. 获取代码，任选一条路线

### 2A 首次下载

```bash
cd "$HOME"
git clone --branch v11-rebuild --single-branch https://github.com/wenzhonghe9876-cloud/ghost-radar-research.git ghost-radar-v11
```

私有仓库要求服务器独立认证。已配置 GitHub SSH 的用户可用下行替换上面的 clone，勿重复克隆。

```bash
git clone --branch v11-rebuild --single-branch git@github.com:wenzhonghe9876-cloud/ghost-radar-research.git "$HOME/ghost-radar-v11"
```

### 2B 已有独立 V11 目录

```bash
cd "$HOME/ghost-radar-v11" && git status --short --branch
```

确认当前为 v11-rebuild 且没有未提交修改，再执行下行。只允许快进更新，避免自动合并。若处于 main、出现冲突或有个人改动，请先保留现场，停止更新。

```bash
git -C "$HOME/ghost-radar-v11" pull --ff-only origin v11-rebuild
```

### 2C 两条路线都要核对

```bash
cd "$HOME/ghost-radar-v11" && git branch --show-current
git log -1 --oneline -- v11/e1_direct.py
git diff 8c1e46af221767d0e26c051550cee799d9fadd34 -- v11/e1_direct.py
```

目标分支为 v11-rebuild。脚本提交为 8c1e46a，文档提交可能更新。最后一条无差异表示脚本与本手册一致。有差异先读变更，勿强制重置。

## 3. 准备独立 Python 环境

首次创建一次。若服务器已有可用 NumPy 环境，可跳过创建和安装，直接用该环境的 python 执行下方检查。

```bash
python3 -m venv "$HOME/venvs/ghost-v11"
source "$HOME/venvs/ghost-v11/bin/activate"
python -m pip install numpy
```

每次重新登录后恢复环境和工作目录。使用自有环境时替换第一行。

```bash
source "$HOME/venvs/ghost-v11/bin/activate"
cd "$HOME/ghost-radar-v11"
python v11/e1_direct.py --check
python v11/e1_direct.py --help
```

看到 S0 PASS 后确认帮助包含 --fast 和 --uncompressed。S0 仅检查解释器和 NumPy 可用性，不代表信号验证通过。

## 4. 首次运行与加速对照

### 4.1 建立唯一运行目录

```bash
mkdir -p "$HOME/ghost-radar-results"
RUN=$(mktemp -d "$HOME/ghost-radar-results/E1_XXXXXXXX") && export RUN
echo "$RUN"
git rev-parse HEAD > "$RUN/commit.txt"
python -m pip freeze > "$RUN/environment.txt"
set -o pipefail
```

确认 RUN 显示有效目录再继续。保留路径供复查。脚本要求输出子目录尚不存在，每次重跑从 4.1 开始。以下每步都须见到 E1 PASS，失败时先看对应日志。

### 4.2 参考组，全帧二维 FFT 和压缩保存

```bash
{ time python v11/e1_direct.py --out "$RUN/ref"; } 2>&1 | tee "$RUN/ref.log"
```

保留完整参照。real 包含进程启动、NumPy 导入、计算和写盘。compute_s 统计建模到验收计算，save_s 统计数组与报告写入，均以秒计。

### 4.3 仅优化重复计算

```bash
{ time python v11/e1_direct.py --fast --out "$RUN/fast"; } 2>&1 | tee "$RUN/fast.log"
```

64 行 IF 完全相同，先计算一次距离 FFT，再广播到 64 行做真实慢时间 FFT。仍输出完整矩阵。没有改变带宽、采样率、窗、精度或 chirp 数。运动、逐 chirp 噪声、时变相位场景禁止直接套用。

### 4.4 测试写盘开销

```bash
{ time python v11/e1_direct.py --fast --uncompressed --out "$RUN/raw"; } 2>&1 | tee "$RUN/raw.log"
du -h "$RUN"/*/signals.npz
cat "$RUN/ref/report.json"
```

第三组只取消 ZIP 压缩，数组类型与内容保持不变。网络盘可能因写入量增加而变慢。对比 ref 与 fast 判断计算收益，对比 fast 与 raw 判断压缩收益。

### 4.5 逐项核验

整段复制，最后的 PY 单独占一行。核对所有报告字段、七个数组、形状、类型及复数值。RD 容许双精度舍入差，其他数组要求逐元素相等。

```bash
python - <<'PY' | tee "$RUN/compare.log"
import json, os
from pathlib import Path
import numpy as np
root = Path(os.environ["RUN"])
def report(name):
    return json.loads((root/name/"report.json").read_text())
ref = report("ref")
if len(ref["checks"]) != 5 or not all(ref["checks"].values()):
    raise SystemExit("Reference checks failed")
with np.load(root/"ref/signals.npz", allow_pickle=False) as a:
    for name in ("fast","raw"):
        if report(name) != ref:
            raise SystemExit(name+" report differs")
        with np.load(root/name/"signals.npz", allow_pickle=False) as b:
            if set(a.files) != set(b.files) or len(a.files) != 7:
                raise SystemExit("Unexpected keys")
            for key in a.files:
                x,y = a[key],b[key]
                if x.shape != y.shape or x.dtype != y.dtype or not np.isfinite(y).all():
                    raise SystemExit(name+" "+key+" format error")
                if key == "rd":
                    print(name, "max abs RD difference", np.max(np.abs(x-y)))
                    np.testing.assert_allclose(y,x,rtol=1e-12,atol=1e-10)
                else:
                    np.testing.assert_array_equal(y,x)
        print(name, "MATCH")
PY
```

两次 MATCH 后才考虑加速选项。相等性门限用于比较计算路径，与测距容差独立。单次计时易受共享服务器负载影响。若要选默认模式，同节点交替运行三组至少 5 轮，比较 real 中位数与文件大小，差异很小时保留参考模式。无需为单帧引入 GPU 启动和传输开销。

## 5. 结果定位与问题处理

```bash
echo "$RUN"
cat "$RUN/commit.txt"
grep -E 'PASS|FAIL|compute_s|save_s|real' "$RUN"/*.log
cat "$RUN/compare.log"
```

复查时可在新终端以 export RUN=实际绝对路径 恢复变量。反馈时提供 commit.txt、ref/report.json、计时行、compare.log 和报错尾部即可。无需上传原始数据或凭据。

| 现象 | 处理 |
|---|---|
| Repository not found / Permission denied | 检查服务器 GitHub 身份与私有仓库权限。凭据勿写入 URL 或聊天 |
| venv 或 pip 不可用 | 使用服务器已有 Python/Conda 环境，或使用实验室提供的软件源 |
| FileExistsError | 从 4.1 创建新目录，保留旧结果 |
| unrecognized arguments | 回到 2B、2C 核对分支及脚本版本 |
| E1 FAIL | 查看 checks 对应项。保留环境、脚本版本和输出，暂停后续扩展 |
| 比较失败 | 保留参考模式，检查数组差异、环境和版本，不放宽阈值掩盖偏差 |

## 6. 当前数据的来源与物理模型

### 6.1 来源和边界

场景与雷达示例来自项目《最小闭环研究交接》及其沿用的旧配置思路，目的为手算复核。参数未经真机标定。旧版 render_rd 支持快速合成和信号处理路径，generate_chunk 中候选点按路径观测加噪、SNR 概率及距离范围筛选。静态源码无法确定历史正式 V10 的实际配置，需另查 manifest。V11 E1 从解析几何重新计算，不读取旧点云、训练权重或实测 ADC。

### 6.2 几何与信号

单站雷达收发同址，雷达 s=(0,0,2) m，点目标 p=(30,20,12) m，速度为零。自由空间直达，单位复幅度。没有引入 RCS、天线方向图、绝对传播损耗或接收机噪声。光速 c=299792458 m/s。

- 单程距离 R=‖p−s‖=√1400 m，往返长度 L=2R，时延 τ=L/c。
- 载频 fc=77 GHz，线性上扫带宽 B=250 MHz，时长 T=25 μs，斜率 S=B/T=10¹³ Hz/s。
- 采样率 fs=80 MHz，每个 chirp 有 N=2000 点，快时间 t=n/fs，n=0…1999。复包络仿真无需以 80 MHz 直接采样 77 GHz 载波。
- 发射包络 x(t)=exp(jπSt²)。接收包络 y(t)=1[t≥τ] exp(jπS(t−τ)²−j2πfcτ)。仅使用同一 chirp 的有效重叠段，前 20 点置零，不模拟上一 chirp 的回波。
- 混频 u(t)=x(t)·conj(y(t))。有效段相位为 2πfcτ+2πSτt−πSτ²，故拍频为正的 Sτ。相邻样点共轭内积的相角乘 fs/(2π) 得连续拍频估计。
- 64 个 chirp 共享相同 u。快时间乘对称 Hann 窗，慢时间用矩形窗。二维 FFT 仅对慢时间中心化，以全图模值最大值作为唯一峰。静止峰在第 32 行，中心化索引为 0。仅报告 Doppler bin，未指定真实帧间隔，未开展测速。
- 距离换算 R̂=c·k·fs/(2SN)。本例未补零、未插值。距离单元间隔不等同于加窗后的双目标分辨能力。

### 6.3 理论参照与验收

| 量 | 预期或判据 |
|---|---|
| 单程距离 / 时延 | 37.41657387 m / 0.249616512 μs |
| 拍频 / FFT 频率间隔 | 2496165.1215 Hz / 40000 Hz |
| 连续索引 / 峰值索引 | 62.404128 / 62，从零开始 |
| FFT 峰频率 / 距离 | 2480000 Hz / 37.174264792 m |
| 有符号误差 | 约 −0.242309 m，绝对值不超过半个距离单元 0.299792458 m |
| 几何与时延 | 相对解析值的绝对误差分别小于 1e−10 m、1e−15 s |
| 相位法拍频 | 与固定参照差小于 0.01 Hz，仅用于理想无噪声案例 |
| 静止目标 | 中心化多普勒索引等于 0 |

几何和时延检查共享解析假设，主要用于发现代码回归。相位法与离散峰值法有不同的误差来源。上述容差不直接用于有噪声或多径场景。

### 6.4 输出字段

| 文件与字段 | 内容 |
|---|---|
| report.json | 参数、环境、有效采样数、理论量、估计量、误差与五项 checks |
| signals.npz 中 t_s、tx、rx | 各 2000 点，时间、单 chirp 发射与接收复包络 |
| IF、rd | 各 64×2000，复数。行表示 chirp 或多普勒单元，列表示采样点或距离单元 |
| range_m、doppler_bin | 2000 点带符号 FFT 距离轴及 64 点中心化多普勒轴。负频率部分不解释为负的真实距离 |

## 7. 后续数据集设计与工程取舍（待实现）

1. E2 验证 y=40 m 有限墙，x∈[−20,80]、z∈[0,40] m。镜像点 (30,60,12)，理想反射点 (20,40,26/3) m。逐段检查边界、方向和遮挡。P0 至 P3 总长依次为 2√1400、√1400+√4600、√1400+√4600、2√4600 m。
2. E3–E4 对每条路径以 τᵢ=Lᵢ/c 生成延迟接收分量，记录复增益来源，先按单路径对照，再叠加接收复信号并去斜。P1/P2 等时延可能增强、抵消或合峰，不能预设四个独立峰。
3. E5–E6 从实际 RD 峰提取候选，记录匹配路径集合、混合与未确定标签。单站距离与多普勒不足以恢复三维位置。模拟角度须按接收方向构造并标明来源，禁止把真值标签当成网络输入。
4. E7–E8 加入可复现噪声及运动，以路径长度变化率核验普通多普勒，再接 EKF。关闭微多普勒。先生成三站短序列，检查坐标、mask、时间戳及各站可见性。
5. 扩展前测每秒帧数、峰值内存、每帧存储量和端到端耗时。优先复用固定几何、窗函数及坐标轴，按帧与路径分块，保留小规模双精度参照。任何降精度、快速频域合成或 GPU 批处理都要核对弱峰、相位抵消、检测率和标签一致性。
6. 正式训练按场景布局与完整轨迹分组划分，再切窗口。保存配置、种子、版本、传感器、路径、候选、标签与数据划分清单。三条基线共用相同检测数据和评估协议。正式样本量、参数分布及泛化范围待小样本验证后确定。

以上阶段尚无本手册可调用的 V11 入口，不运行旧版生成命令替代。
