from validate54 import *


def sample(seq):
    v = evaluate(seq)
    return [v["TP"], v["FP"], v["FN"], v["rms_gospa"] ** 2]


def aggregate(x):
    t, p, n, g = x.mean(1).T
    return np.stack([2 * t / (2 * t + p + n), t / (t + n), np.sqrt(g)], 1)


if __name__ == "__main__":
    cfg = json.loads(Path("choice.json").read_text())
    model54 = gate()
    model54.load_state_dict(torch.load(f"model{cfg['alpha']}.pt", weights_only=True))
    report = []
    for tag in ["shift", "final"]:
        A = independent(tag)
        B = apply(*pack(tag, cfg["alpha"]), model54.eval(), cfg["cut"])
        ix = np.random.default_rng(54).integers(len(A), size=(5000, len(A)))
        x, y = [aggregate(np.array([sample(l) for l in seq])[ix]) for seq in (A, B)]
        for metric, (lo, hi) in zip(
            ["F1", "recall", "rms_gospa"], np.percentile(y - x, [2.5, 97.5], axis=0).T
        ):
            report.append(dict(tag=tag, metric=metric, lo=lo, hi=hi))
        save("intervals", report)
