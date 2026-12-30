# V11.5.4 研究复核分支

在 Linux 下进入含 run54.sh 的目录。GitHub 继承 experiment/v1153-baselines 的 experiments/v1153，压缩包顶层为 V1154。使用 Python 3.12、PyTorch 2.9 CPU、NumPy 2.3.5、SciPy 1.17、h5py 3.16、Matplotlib 3.10.8、Noto Sans CJK 字体。不要加载来源未知的 pickle。脚本会覆盖当前目录的同名实验结果。

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scipy==1.17.0 h5py==3.16.0 matplotlib==3.10.8
bash run54.sh
~~~

全新 Git 检出将先执行 run53.sh 重建冻结基线和回归缓存。随附 ZIP 已有缓存，若只复核评分，可依次执行 python validate54.py、python plot54.py、python stress54.py 和 python uncertainty54.py。绘图默认使用 /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc，其他系统请按实际字体路径调整。run54.sh 的各模块已分阶段执行，未另行从空环境整套再训练。

- data54.py 建立 25 条校准、10 条开发、20 条新布局序列。B7 用冻结 mix50.pt，B3 至 B6 是 B1 上的残差修正。
- gate54.py 从已知地图计算反射配对、穿越比例与地下标记。触发 EKF 后保持六帧，失活重置。发布头输出匹配可靠度代理，不是鬼影分类真值。
- tune54.py 比较 18 组组合，输出 choice.json。固定 0.65 和 0.55 后运行 validate54.py。历史集的 B2 至 B6 沿用 frames53.csv 和 scores53.csv。shift 为新布局，final 为旧回归。逐帧折线按帧号跨序列汇总。
- stress54.py 的 EKFOff 和 MapOff 在执行前禁用分支，区别于 NoEKF、NoMap 仅清零门控输入。MapShift 是竖直墙面沿法线平移 2 m，Always 为常开。均未单独重训。
- pairs54.csv 为共同真值比较，intervals54.csv 为 Gate54 减 B7 的序列级配对区间。两批集合误差均降低，坐标增益没有显著证据。尚无全量 IF、实机或独立跨传感器结论。
