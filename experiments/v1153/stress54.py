from validate54 import *


@torch.inference_mode()
def stress():
    cfg = json.loads(Path("choice.json").read_text())
    alpha = cfg["alpha"]
    cut = cfg["cut"]
    net = gate()
    net.load_state_dict(torch.load(f"model{alpha}.pt", weights_only=True))
    net.eval()
    report = []
    for tag in ["shift", "final"]:
        rows = independent54(tag, alpha)
        data = read(tag + "50.pkl")
        for variant in ["EKFOff", "MapOff", "MapShift", "Always"]:
            result = []
            duty = []
            for seq, (j, p, m, b, y) in zip(rows, data, strict=True):
                M = panels(j)
                if variant == "MapShift":
                    M[0][1:] += 2 * M[1][1:]
                cond = Conditional(b, M)
                L = []
                for t, r in enumerate(seq):
                    z = cond.step(
                        r, p[t], m[t], force=variant == "Always", variant=variant
                    )
                    duty.append(z[2])
                    L.append(process(r, z, net, cut, variant))
                result.append(L)
            score = summarize(result)
            print(
                tag, variant, score["RMSE"], score["F1"], score["rms_gospa"], flush=True
            )
            report.append(dict(tag=tag, variant=variant, duty=np.mean(duty), **score))
            save("stress", report)


if __name__ == "__main__":
    stress()
