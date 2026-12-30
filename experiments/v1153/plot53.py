import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

rows = list(csv.DictReader(open("frames53.csv")))
fig, axes = plt.subplots(
    3, 3, figsize=(15, 9), sharex=True, sharey="row", layout="constrained"
)
for col, names in enumerate(
    [["B1", "B2", "B3"], ["B4", "B5", "B6"], ["B7", "Mean", "Gate"]]
):
    for ax, (key, title) in zip(
        axes[:, col],
        [("RMSE", "Matched RMSE (m)"), ("F1", "F1"), ("rms_gospa", "RMS GOSPA (m)")],
    ):
        for k, color, ls in zip(
            names, ["#146487", "#de7419", "#218859"], ["-", "--", ":"]
        ):
            sub = [r for r in rows if r["method"] == k]
            ax.plot(
                [int(r["t"]) for r in sub],
                [float(r[key] or "nan") for r in sub],
                ls,
                color=color,
                lw=1.9,
                label=k,
            )
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        if not col:
            ax.set_ylabel(title)
    axes[0, col].legend(
        ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False
    )
    axes[2, col].set_xlabel("Frame index (20 Hz)")
fig.suptitle(
    "V11.5.3   /   50 simulated sequences per frame   ·   Missing RMSE = no matches",
    fontsize=16,
)
fig.savefig("V1153.png", dpi=150)
