# Ghost Radar V11｜从 GitHub 到实验室服务器的完整操作手册

2026-12-14 · S0 环境核验与 E1 静止直达 · 首次执行按 0–5 节顺序操作，日常复跑见第 10 节。命令使用 Bash，同一终端内运行。所有数值均为理论预期，未取得实验室服务器实测结果。

[仓库入口](https://github.com/wenzhonghe9876-cloud/ghost-radar-research) · [V11 工作分支](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/tree/v11-rebuild) · [本手册对应脚本](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/blob/8c1e46af221767d0e26c051550cee799d9fadd34/v11/e1_direct.py) · [原始 E1](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/commit/f101e0b4bdad6ecc44acccfceb4062de9e60afd4) · [旧版生成逻辑](https://github.com/wenzhonghe9876-cloud/ghost-radar-research/blob/7ec33ad9fa81d4f2b4573ea83e9478d1a593abe5/uav_torch/radar_torch.py)

**本轮交付范围**  生成一帧可复算的标准信号和报告。64 个 chirp 属于同一帧，不能当作 64 个独立训练样本。尚未生成 V11 训练集。无墙、无鬼影、无噪声、无旋翼调制、无阵列测角。保留 V10 资产，所有输出写到仓库外。

## 0. 在 Windows 上准备连接

**首次执行路线**  联网保存本页 → 连接校园 VPN → SSH 登录 → 核对资源 → 获取 V11 → 检查环境 → 三组实验 → 比对结果 → 带回报告。第 6–7 节讲解模型，第 8–9 节用于规划资源，不属于首次运行的前置条件。

### 0.1 连接 VPN 前准备离线说明

在 GitHub 打开本页，点击 Download raw file 保存 Markdown，或用浏览器打印为 PDF 供断网时查阅。手册可离线查看，项目代码仍由服务器直接获取。记录学校提供的服务器地址、账号、SSH 端口及调度要求。不要把密码、令牌或私钥写进手册。

| 网络情况 | 操作选择 |
|---|---|
| 学校允许分隧道 | 使用校园 VPN 客户端官方提供的分流功能，按管理员配置访问内网 |
| 强制全隧道且 GPT 不可用 | 先保存手册，连接后执行任务，确认任务已托管再断开 VPN |
| 临时需要查阅说明 | 可用手机移动网络查看非敏感说明，勿传输未经许可的实验室数据 |
| 学校允许虚拟机接入 | 可在虚拟机中运行 VPN 和 SSH，先确认客户端支持和学校政策 |

不要自行改写学校强制路由或 DNS。个人电脑上的 GPT 访问、服务器到 GitHub 的访问、私有仓库认证是三个独立问题。

### 0.2 登录服务器

在 Windows PowerShell 中执行以下两种方式之一。把 USER、HOST 和 PORT 替换为实验室提供的值。首次连接先向管理员核对主机密钥指纹。

```powershell
ssh USER@HOST
```

指定非默认端口时使用：

```powershell
ssh -p PORT USER@HOST
```

出现 Linux 提示符后再运行下文 Bash 命令。SSH 超时先确认 VPN 已连接及主机、端口正确，认证失败请检查服务器账号和 SSH 密钥。

### 0.3 需要断开 VPN 时保护任务

E1 可直接在前台跑完。对于允许持久会话的节点，想中途离线时先执行：

```bash
tmux -V
tmux ls
tmux new -s radar_v11
```

第一次执行 tmux ls 可能提示没有会话。已有同名会话时改用 tmux attach -t radar_v11。进入会话后执行第 1–5 节。启动任务后按 Ctrl+B，松开再按 D，看到 detached 后用 tmux ls 确认会话仍在，再执行 exit 退出 SSH 并断开 VPN。只粘贴到终端里但尚未执行的下一条命令不会自动运行。

重新连接 VPN，SSH 登录同一台机器后执行：

```bash
tmux ls
tmux attach -t radar_v11
```

tmux 只能维持会话，无法抵御节点重启、作业到期或账号清理，也不会自动恢复实验进度。若集群采用 Slurm，按实验室模板申请计算资源或提交批作业，使用 squeue -u "$USER" 查看排队状态。不要在登录节点启动大规模训练。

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

### 1.1 评估后续训练资源（可选）

```bash
lscpu
free -h
df -hT
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL,TRAN
findmnt -t nfs,nfs4,cifs,ceph,lustre
id
lsusb -t
nvidia-smi
```

依次查看 CPU、内存、可用空间与文件系统、块设备、常见共享挂载、用户组、USB 总线和 GPU。命令缺失或无输出不代表设备不存在。GPU 应在分配到的节点检查。df 的可用空间可能大于个人配额，另查实验室配额规则。已有 PyTorch 训练环境时可在该环境执行：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

E1 不依赖 PyTorch。无需为了这个检查安装训练框架。

### 1.2 测试服务器能否读取私有分支

```bash
git ls-remote --exit-code https://github.com/wenzhonghe9876-cloud/ghost-radar-research.git refs/heads/v11-rebuild
```

正常会显示提交哈希和分支名。使用 SSH 密钥的用户可改用第 2A 节的 SSH 地址。若服务器禁止外网，请管理员提供合规镜像或批准的离线传输途径。若必须避免本地保存代码，优先使用服务器可访问的镜像。离线快照可能没有 .git，须单独记录提交版本，跳过依赖 Git 的更新命令。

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

## 8. 数据规模与训练计划

**以下是容量预算，尚未执行。** V10 的实际轨迹数、划分和微多普勒设置须依据服务器上的 manifest 及运行配置核实。V11 E1 每次只有一帧，重复运行同一静止场景不增加独立样本。

| 阶段 | 独立场景序列数 | 每序列帧数 | 联合场景帧数 | 决策 |
|---|---:|---:|---:|---|
| D0 | 20 | 100 | 2,000 | 几何与信号回归测试 |
| D1 | 300 | 200 | 60,000 | 验证接口、生成吞吐量、基线短跑 |
| D2 | 3,000 | 200 | 600,000 | 第一轮完整训练预算 |
| D3 | 10,000 | 200 | 2,000,000 | 正式实验候选规模 |
| D4 | 30,000 | 200 | 6,000,000 | 仅在学习曲线支持时扩展 |

一帧代表同一时刻的多站观测。多目标时以场景序列为分组单位，避免同一场景的不同目标跨集合。若每帧间隔 0.1 s，200 帧首尾间隔 19.9 s，该时间设置尚未确定。

### 8.1 拟议采样分布

| 维度 | 初始配比，待验证 |
|---|---|
| 雷达数量 | 3/5/8 站分别占 40%/35%/25%，同时改变布局和高度 |
| 目标数量 | 1/2/3/5/8 架分别占 30%/25%/20%/15%/10% |
| 轨迹 | 直线 10%，矩形、圆形、八字形、螺旋形各 15%，随机平滑 20%，组合 10% |
| 环境 | 开阔 10%，单墙 15%，双墙 20%，多建筑 25%，地面与建筑联合反射 20%，复杂遮挡 10% |

配比为工程假设，采用分层采样并检查稀有组合覆盖。拟采用 300 m × 300 m 区域。静止正频率半谱上界约为 c·fs/(4S)=599.58 m，仅为采样限制，不能当作真实有效探测距离。长路径以往返总长的一半核查，还须预留运动频移和接收带宽余量。

### 8.2 判断数据量是否足够

按布局和完整序列先分组，再切窗口。以 10,000 个序列、每序列 200 帧、窗口 16 帧、步长 4 帧为例，每条产生 floor((200−16)/4)+1=47 个窗口。按 70%/15%/15% 划分约为 329,000 / 70,500 / 70,500 个窗口。重叠窗口高度相关。若按布局分组导致比例略有变化，优先防止数据泄露。

固定独立验证集和测试集，用 2、6、20、60、100、200 万帧等递增预算做学习曲线。必要时扩至 400 万。记录三维定位 RMSE、P95、鬼影 Precision/Recall/F1、跟踪丢失率、跨场景误差、吞吐量与显存。多随机种子重复，若验证收益低于训练波动且困难场景稳定，可停止扩充。测试集留到最终评估。

三条基线依次为 DBSCAN + 匈牙利关联 + EKF、CNN + 单向 LSTM、无额外物理损失的基础感知网络。先统一短跑再完整训练，后续单列双向网络、门控、动态权重与 EKF 残差消融。

## 9. 服务器硬盘与性能规划

### 9.1 估算容量

按 200 万联合帧、平均约 5 站估算 1000 万次单站观测。按第 8 节比例严格计算均值为 4.95 站。下表采用十进制单位、未压缩数组，未计元数据、备份和缓存。

| 每次观测保存内容 | 估算总量 |
|---|---:|
| 64×2000 complex64 IF | 10.24 TB |
| 同形状 complex64 RD | 10.24 TB |
| 同时保存两者 | 20.48 TB |
| 64×256 float32 RD 幅度示例 | 655.36 GB |
| 64 个点 × 12 个 float32 特征 | 30.72 GB |

E1 使用双精度复数，实际压缩率随噪声和重复度变化。不能按静止 E1 的压缩率外推。裁剪 RD、丢弃相位或降低精度前，要验证弱峰、相消、标签和下游定位误差。预估正式空间时，用代表性分片的实测字节数除以场景帧数再乘目标帧数，另加缓存、备份和检查点预算。

### 9.2 外接硬盘决策

优先确认已有共享盘和个人配额。服务器内置 NVMe 用于当前训练和缓存，外接 SSD 可放训练分片，HDD 或 NAS 用于原始案例和历史归档。此前讨论的 0.5–1 TB 内置盘、2–4 TB SSD 和 8–16 TB HDD 仅为分层存储示例，无法容纳全部未压缩双份数据。先测再选。

个人电脑插入硬盘不会自动出现在远程服务器。机房实体接入、供电、挂载及写权限先由管理员确认。USB 总线标称速度不等于实际吞吐量。已有授权挂载点时把示例路径改成真实目录，在计算节点执行：

```bash
DATA_ROOT=/mnt/your_assigned_disk
findmnt -T "$DATA_ROOT"
df -hT "$DATA_ROOT"
test -d "$DATA_ROOT" && test -w "$DATA_ROOT" && echo "directory writable"
```

核对 SOURCE 和 TARGET 确属预期磁盘。挂载丢失时同名目录可能落到系统盘，即使可写也要停止。确认挂载、配额和权限后，若要把本轮结果写到外盘，用以下命令替代 4.1 中创建 RUN 的两行，接着按 4.1 记录版本和环境。

```bash
mkdir -p "$DATA_ROOT/$USER/ghost-radar-results" &&
RUN=$(mktemp -d "$DATA_ROOT/$USER/ghost-radar-results/E1_XXXXXXXX") && export RUN
echo "$RUN"
```

不要自行格式化、强制卸载或在写入时拔盘。重要结果至少保留一份独立副本。

### 9.3 工程优化顺序

先测计算与保存的占比，再考虑固定几何预计算、批量 FFT、GPU 分块、异步写盘和 HDF5 分片。按连续时间窗口读取，减少随机小文件访问。以双精度 CPU 为参照，逐项验证精度和吞吐量。三层保存策略为少量完整物理案例、全量必要训练特征和标签、所有场景的配置与随机种子。GPU 生成器、断点续生成和自动训练报告仍待实现。

## 10. 日常复跑和结果交接

1. 在可联网时查看分支更新并保存手册。连接 VPN 后 SSH 登录，若有旧任务先恢复会话。不要在运行中的工作目录更新代码。
2. 任务结束后按 2B 更新，按 2C 核对版本，按第 3 节恢复环境。脚本变更时重复第 4 节三组对照。
3. 相同版本已经通过对照时，重新执行 4.1，再执行 4.2 或已通过验证的最快组。需要完整报告时保留参考组。不要把重复运行 E1 当作创建新样本。
4. 记录 RUN 的绝对路径。若学校允许将非敏感结果带回电脑，保持 VPN 在线，在 Windows 新开 PowerShell 窗口运行以下命令。替换 USER、HOST 和整个远端路径，使用非默认端口时在 scp 后加大写 -P 和端口号。

```powershell
scp USER@HOST:/absolute/path/E1_XXXXXXXX/ref/report.json ./E1_report.json
scp USER@HOST:/absolute/path/E1_XXXXXXXX/compare.log ./E1_compare.log
```

仅运行 fast 时把 ref 换为 fast，未比较时跳过第二行。也可只复制脱敏的终端结果。确认文件可读后退出 SSH、断开 VPN。无需复制仓库、密钥或原始 IF 数据。

### 反馈模板

```text
脚本提交 / Python / NumPy =
S0 PASS 或错误 =
五项 checks =
理论距离 / 检测距离 / 误差 =
峰值 bin / 多普勒 bin =
ref、fast、raw 的 compute_s / save_s / real =
两项 MATCH / 最大 RD 差异 =
可用配额 / 实际挂载类型 =
报错末尾或未完成步骤 =
```

只有参考组物理检查通过才进入 E2。加速组不一致时先保留参考实现单独排查。未看到服务器输出前不报告实测速度和实验通过结论。
