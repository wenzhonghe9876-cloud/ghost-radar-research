# 定位权重实验｜目标机器运行清单

以下是 Windows PowerShell 示例，必须把路径换成正式 V10 的 manifest 与同架构 CNN 旧权重。先备份旧运行目录，不在原文件夹覆盖权重或数据。环境依赖见 `uav_torch/requirements.txt`。

1. 解压 ZIP 后在 `uav_torch` 打开 PowerShell，安装依赖并检查：

```powershell
python -m pip install -r .\requirements.txt
python .\check_environment.py --device cuda
python .\check_physics_compat.py
```

2. 设置已核对的路径，确保 `Test-Path` 均为 `True`：

```powershell
$Manifest = 'D:\\正式数据\\manifest.json'
$Ckpt = 'D:\\旧CNN运行\\last.pt'
Test-Path -LiteralPath $Manifest
Test-Path -LiteralPath $Ckpt
```

3. 先用 `--steps-per-epoch 2 --val-batches 2 --epochs 2` 在新目录做接线冒烟，仅验证命令能跑、日志/断点存在。正式实验必须移除两个 batch 限制，四组保持相同窗口、步长、预算、种子和初始化。下面示例使用继承的 `model` 权重、无几何/运动项；若实际应使用 EMA，将所有组统一改为 `--init-weights ema_model`。

```powershell
$Common = @('--manifest',$Manifest,'--model','cnn','--init-checkpoint',$Ckpt,'--init-weights','model','--window','16','--stride','8','--epochs','8','--batch-size','4','--workers','0','--device','cuda','--seed','42','--lr','1e-5','--lambda-geo','0','--lambda-motion','0')
python .\train_physics_preprocessed.py @Common --loss-policy original --out .\runs\cnn_A0
python .\train_physics_preprocessed.py @Common --loss-policy fixed2 --out .\runs\cnn_A1
python .\train_physics_preprocessed.py @Common --loss-policy feedback --out .\runs\cnn_D
```

如果 IF 数据已建立并校验 MD 缓存，所有组的 `$Common` 同加 `--md-cache 缓存目录`；若是无微多普勒的 RD 数据，所有组同加 `--allow-no-micro`。`window/stride` 必须与旧权重和预处理协议一致。CLI 会检查 checkpoint 的架构修订与配置哈希，不通过时先核对来源，切勿删掉检查。

4. 查看各组 `initial_validation.json`、`training_log.json`、`last.pt`、合格时的 `best_position.pt`、`wall_clock.json`。动态组看每轮 `position_weight_used`、`position_weight_next`、`policy_reason` 与 `ema` 指标。若始终不生成 `best_position.pt`，表示没有符合分类约束的检查点，不能直接选最小定位误差。仅在验证集选择最终组/检查点，再对 test 做一次统一评价。训练墙钟与 MD 缓存构建时间分开报告。

5. 断点：使用 `--resume` 代替 `--init-checkpoint`，其余参数保持原运行完全一致（包括 `--init-weights` 和 `--loss-policy`），`--out` 指向原组目录。仅能续接本入口生成的 `last.pt`。示例：

```powershell
$Resume = @('--manifest',$Manifest,'--model','cnn','--resume','.\runs\cnn_D\last.pt','--init-weights','model','--window','16','--stride','8','--epochs','8','--batch-size','4','--workers','0','--device','cuda','--seed','42','--lr','1e-5','--lambda-geo','0','--lambda-motion','0')
python .\train_physics_preprocessed.py @Resume --loss-policy feedback --out .\runs\cnn_D
```

**验证状态：**本交接环境仅完成语法编译与调度器纯 Python 冒烟；缺 PyTorch/GPU，也缺真实 V10 checkpoint/manifest，未完成端到端训练。若实际旧权重格式不兼容，应先提供原 V10 运行目录，不盲目改格式或替换网络。
