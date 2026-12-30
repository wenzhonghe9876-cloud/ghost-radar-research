from gate54 import *

log = []
for alpha in [0.65, 0.48, 0.35]:
    net = fit(*pack("cal", alpha))
    torch.save(net.state_dict(), f"model{alpha}.pt")
    rows, packs = pack("dev", alpha)
    for c in [0, 0.25, 0.4, 0.55, 0.7, 0.85]:
        v = summarize(apply(rows, packs, net, c))
        log.append(dict(alpha=alpha, cut=c, **v))
        print(
            alpha,
            c,
            *[
                round(v[k], 5)
                for k in ["RMSE", "F1", "rms_gospa", "jerk_med", "FP", "FN"]
            ],
            flush=True,
        )
base = summarize(independent("dev"))
best = min(
    [
        r
        for r in log
        if r["recall"] >= base["recall"] - 0.02 and r["RMSE"] <= base["RMSE"]
    ],
    key=lambda r: r["rms_gospa"],
)
Path("choice.json").write_text(json.dumps(best))
with open("tune54.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=list(log[0]))
    w.writeheader()
    w.writerows(log)
