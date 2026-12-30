from gate54 import *
from reference50 import run as baseline


def save(name, L):
    with open(name + "54.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(L[0]))
        w.writeheader()
        w.writerows(L)


@torch.inference_mode()
def live(items, expected, net, alpha, cut):
    n = model()
    times = []
    for index in range(0, len(items), len(items) // 5):
        j, p, m, b, y = items[index]
        tr = Tracker()
        hist = {}
        st = Continuity(alpha)
        cond = Conditional(b, panels(j))
        for t in range(len(p)):
            start = time.perf_counter()
            r = tr.step(torch.tensor(p[t]), torch.tensor(m[t]), torch.tensor(b))
            d, q = n(torch.tensor(r["feat"]))
            prob = q.sigmoid().numpy()
            z = publish(r, d.numpy(), prob, hist, 0.1, 8)
            conf = dict(zip(r["ids"], prob))
            r = st.update(dict(z, reliability=[conf.get(i, 0.0) for i in z["ids"]]))
            z = cond.step(r, p[t], m[t])
            netrow = dict(r, episode=j["episode_id"], frame=t)
            out = process(netrow, z, net, cut, "Gate54")
            times.append((time.perf_counter() - start) * 1000)
            ref = expected[index][t]
            assert ref["ids"] == out["ids"]
            np.testing.assert_allclose(xyz(ref["pred"]), xyz(out["pred"]), atol=1e-5)
    return dict(
        n=len(times),
        p50=np.median(times),
        p95=np.percentile(times, 95),
        p99=np.percentile(times, 99),
        over50=int(sum(np.array(times) > 50)),
    )


if __name__ == "__main__":
    cfg = json.loads(Path("choice.json").read_text())
    alpha = cfg["alpha"]
    cut = cfg["cut"]
    net = gate()
    net.load_state_dict(torch.load(f"model{alpha}.pt", weights_only=True))
    net.eval()
    scores = []
    frames = []
    pairs = []
    env = []
    lat = []
    seen = set()
    for tag in ["cal", "dev", "shift", "final"]:
        items = read(tag + "50.pkl")
        for j, *_ in items:
            assert not seen.intersection([j["layout_seed"], j["episode_seed"]])
            seen.update([j["layout_seed"], j["episode_seed"]])
        if tag in ("cal", "dev"):
            continue
        base = load_rows(tag)
        alg = dict(B1=base, B7=independent(tag))
        if tag == "shift":
            alg["B2"] = [
                baseline(i, (0.16, 0.00872665, 0.00872665, 0.25)) for i in items
            ]
            for k in ["B3", "B4", "B5", "B6"]:
                alg[k] = residual(base, k)
        old = gate_net()
        old.load_state_dict(torch.load("gate53.pt", weights_only=True))
        alg["Gate53"] = [
            [fuse(a, b, old) for a, b in zip(A, B)] for A, B in zip(base, alg["B7"])
        ]
        rows, packs = pack(tag, alpha)
        duty = np.mean([z[2] for L in packs for z in L])
        for k in ["NoMap", "NoEKF", "Gate54"]:
            alg[k] = apply(rows, packs, net, cut, k)
        for k, L in alg.items():
            v = summarize(list(L))
            scores.append(dict(tag=tag, method=k, **v))
            print(
                tag,
                k,
                *[
                    round(v[key], 5)
                    for key in ["RMSE", "F1", "recall", "rms_gospa", "jerk_med"]
                ],
                flush=True,
            )
            for t, R in enumerate(zip(*L, strict=True)):
                frames.append(
                    dict(
                        tag=tag,
                        method=k,
                        t=t,
                        **evaluate([dict(r, frame=0) for r in R]),
                    )
                )
            for e in sorted(set(i[0]["environment"] for i in items)):
                env.append(
                    dict(
                        tag=tag,
                        method=k,
                        env=e,
                        **evaluate(
                            [
                                r
                                for i, A in zip(items, L)
                                if i[0]["environment"] == e
                                for r in A
                            ]
                        ),
                    )
                )
        for ref in ["B1", "B7", "Gate53", "NoMap", "NoEKF"]:
            pairs.append(dict(tag=tag, ref=ref, **paired(alg[ref], alg["Gate54"])))
        lat.append(
            dict(tag=tag, duty=duty, **live(items, alg["Gate54"], net, alpha, cut))
        )
        for name, L in [
            ("scores", scores),
            ("frames", frames),
            ("pairs", pairs),
            ("env", env),
            ("latency", lat),
        ]:
            save(name, L)
