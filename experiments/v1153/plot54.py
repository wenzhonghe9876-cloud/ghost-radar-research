import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from matplotlib.font_manager import FontProperties

plt.rcParams["font.family"] = FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
).get_name()
plt.rcParams.update(
    {"axes.spines.top": False, "axes.spines.right": False, "font.size": 12}
)


def table(path):
    return list(csv.DictReader(open(path)))


def draw(tag, groups, file):
    data = [r for r in table("frames54.csv") if r["tag"] == tag]
    if tag == "final":
        data.extend(
            r for r in table("frames53.csv") if r["method"] not in ["B1", "B7", "Gate"]
        )
    fig, axes = plt.subplots(
        3, len(groups), figsize=(16, 9), layout="constrained", sharex=True, sharey="row"
    )
    for col, names in enumerate(groups):
        for ax, (key, label) in zip(
            axes[:, col],
            [
                ("RMSE", "匹配位置 RMSE (m) ↓"),
                ("F1", "F1 ↑"),
                ("rms_gospa", "RMS GOSPA (m) ↓"),
            ],
        ):
            for k, color, style in zip(
                names,
                ["#69798a", "#e47c24", "#00786b", "#6d49ac"],
                ["-", "--", ":", "-."],
            ):
                rows = [r for r in data if r["method"] == k]
                assert len(rows) == (48 if tag == "shift" else 64)
                ax.plot(
                    [int(r["t"]) for r in rows],
                    [float(r[key] or "nan") for r in rows],
                    style,
                    label=k,
                    color=color,
                    lw=2.2,
                )
            if not col:
                ax.set_ylabel(label)
            ax.grid(alpha=0.2)
        axes[0, col].legend(
            ncol=len(names), loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False
        )
        axes[-1, col].set_xlabel("帧序号  /  20 Hz")
    fig.suptitle(
        ("新布局检验  ·  20 条序列" if tag == "shift" else "历史回归  ·  50 条序列")
        + "     |     逐帧汇总，零匹配的定位误差留空",
        fontsize=18,
    )
    fig.savefig(file + ".png", dpi=135)


for tag in ["shift", "final"]:
    draw(
        tag,
        [["B1", "B2", "B3"], ["B4", "B5", "B6"], ["B7", "Gate53", "Gate54"]],
        tag + "54",
    )
    draw(
        tag,
        [["B7", "Gate54"], ["NoMap", "Gate54"], ["NoEKF", "Gate54"]],
        tag + "ablation54",
    )
