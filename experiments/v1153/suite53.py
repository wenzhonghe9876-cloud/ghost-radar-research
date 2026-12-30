from policy50 import publish, model
from heads53 import *
from copy import deepcopy


def mapped(r):
    return {i: k for k, i in matches(r).items()}


class Continuity:
    def __init__(self, alpha=0.5):
        self.pos = xyz([])
        self.vel = xyz([])
        self.keys = []
        self.count = 0
        self.alpha = alpha

    def update(self, r):
        z = xyz(r["pred"])
        keys = [None] * len(z)
        v = np.zeros_like(z)
        if len(z) and len(self.pos):
            pred = self.pos + 0.05 * self.vel
            dis = np.linalg.norm(pred[:, None] - z, axis=2)
            ii, jj = linear_sum_assignment(np.where(dis < 5, dis, 1e5))
            for i, j in zip(ii, jj):
                if dis[i, j] >= 5:
                    continue
                keys[j] = self.keys[i]
                e = z[j] - pred[i]
                if self.age[i] >= 2:
                    gain = max(self.alpha, min(1.0, dis[i, j] / 1.2))
                    z[j] = pred[i] + gain * e
                    v[j] = self.vel[i] + 0.18 * e / 0.05
                else:
                    v[j] = (z[j] - self.pos[i]) / 0.05
        ages = dict(zip(self.keys, getattr(self, "age", [])))
        self.age = [ages.get(k, 0) + 1 for k in keys]
        for j, k in enumerate(keys):
            if k is None:
                self.count += 1
                keys[j] = self.count
        self.pos = z
        self.vel = v.clip(-25, 25)
        self.keys = keys
        return dict(r, ids=keys, pred=z.tolist())


def quality(seq):
    hist = {}
    jerk = []
    sw = opp = 0
    for r in seq:
        now = {}
        for i, a in mapped(r).items():
            key = r["ids"][a]
            old = hist.get(i)
            if old:
                opp += 1
                sw += old[0] != key
            vals = ((old[1] if old and old[0] == key else []) + [r["pred"][a]])[-4:]
            if len(vals) == 4:
                jerk.append(np.linalg.norm(np.diff(vals, n=3, axis=0)) / 0.05**3)
            now[i] = key, vals
        hist = now
    return sw, opp, jerk


def summarize(L):
    v = evaluate(sum(L, []))
    s, o, j = zip(*(quality(l) for l in L))
    return dict(
        **v, IDSW=sum(s), opp=sum(o), jerk_med=np.median([np.median(a) for a in j if a])
    )


def read(path):
    return pickle.loads(Path(path).read_bytes())


@torch.inference_mode()
def independent(tag):
    n = model()
    out = []
    for job, seq in read(tag + "51early.pkl"):
        state = Continuity(0.65)
        h = {}
        rows = []
        for r in seq:
            d, q = n(torch.tensor(r["feat"]))
            prob = q.sigmoid().numpy()
            z = publish(r, d.numpy(), prob, h, 0.1, 8)
            confidence = dict(zip(r["ids"], prob))
            rows.append(
                state.update(
                    dict(z, reliability=[confidence.get(i, 0.0) for i in z["ids"]])
                )
            )
        out.append(rows)
    return out


@torch.inference_mode()
def residual(base, name):
    net = {"B4": GRUHead, "B5": Head, "B6": Dual}.get(name)
    weights = torch.load(name + ".pt", weights_only=True)
    if net:
        net = net()
        net.load_state_dict(weights)
        net.eval()
    out = []
    for seq in base:
        h = {}
        rows = []
        for r in seq:
            h = {i: h[i] for i in r["ids"] if i in h}
            x = (window if name == "B6" else step)(r, h)
            p = xyz(r["pred"])
            if len(p):
                delta = net(x) if net else x.flatten(2) @ weights
                p = p + delta.numpy()
            rows.append(dict(r, pred=p.tolist()))
        out.append(rows)
    return out


def links(a, b):
    # B7 determines track inventory. No truth, future observations or target IDs.
    p, q = xyz(a["pred"]), xyz(b["pred"])
    dist = np.linalg.norm(p[:, None] - q[None], axis=-1)
    ii, jj = linear_sum_assignment(np.where(dist <= 2, dist, 1e6))
    for i, j in zip(ii, jj):
        if dist[i, j] <= 2:
            d = p[i] - q[j]
            yield j, d, [
                *abs(d),
                dist[i, j],
                b["reliability"][j],
                min(np.linalg.norm(a["vel"][i]) / 10, 3),
            ]


def gate_net():
    return nn.Sequential(nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 1), nn.Sigmoid())


def train_gate():
    rows = []
    for A, B in zip(load_rows("val"), independent("val"), strict=True):
        for a, b in zip(A, B, strict=True):
            assert a["episode"] == b["episode"] and a["frame"] == b["frame"]
            idx = matches(b)
            for j, d, f in links(a, b):
                if j in idx:
                    rows.append((d, f, np.subtract(b["truth"][idx[j]], b["pred"][j])))
    d, x, y = [torch.Tensor(np.stack(v)) for v in zip(*rows)]
    torch.manual_seed(53)
    net = gate_net()
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(150):
        loss = (net(x) * d - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(net.state_dict(), "gate53.pt")
    return net.eval()


@torch.inference_mode()
def fuse(a, b, gate):
    z = xyz(b["pred"]).copy()
    for j, d, f in links(a, b):
        w = 0.5 if gate is None else gate(torch.Tensor(f)).item()
        z[j] += w * d
    return dict(b, pred=z.tolist())


def write(name, rows):
    with open(name + "53.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(base, out):
    stats = []
    for A, B in zip(base, out, strict=True):
        ea = eb = n = changed = 0
        for a, b in zip(A, B, strict=True):
            ma, mb = mapped(a), mapped(b)
            for i in ma.keys() & mb.keys():
                y = np.asarray(a["truth"][i])
                p, q = np.asarray(a["pred"][ma[i]]), np.asarray(b["pred"][mb[i]])
                ea += sum((p - y) ** 2)
                eb += sum((q - y) ** 2)
                changed += int(np.linalg.norm(p - q) > 1e-6)
                n += 1
        stats.append((ea, eb, n, changed))
    s = np.array(stats)

    def delta(z):
        a, b, n, _ = z.T
        return np.sqrt(b / n) - np.sqrt(a / n)

    boot = s[np.random.default_rng(53).integers(len(s), size=(5000, len(s)))].sum(1)
    lo, hi = np.percentile(delta(boot), [2.5, 97.5])
    return dict(
        common=int(s[:, 2].sum()),
        changed=int(s[:, 3].sum()),
        delta_m=delta(s.sum(0)),
        lo=lo,
        hi=hi,
    )


def main():
    gate = train_gate()
    base = load_rows("final")
    alg = {"B1": base, "B2": read("B2.pkl")}
    for name in ["B3", "B4", "B5", "B6"]:
        alg[name] = residual(base, name)
    alg["B7"] = independent("final")
    for name, net in [("Mean", None), ("Gate", gate)]:
        alg[name] = [
            [fuse(a, b, net) for a, b in zip(A, B, strict=True)]
            for A, B in zip(base, alg["B7"], strict=True)
        ]
    scores = []
    frames = []
    pairs = []
    episodes = []
    items = read("final50.pkl")
    assert len(items) == 50 and len(set(j["episode_id"] for j, *_ in items)) == 50
    for k, L in alg.items():
        for seq, (j, _, _, _, truth) in zip(L, items, strict=True):
            assert len(seq) == 64
            for t, r in enumerate(seq):
                assert (
                    r["episode"] == j["episode_id"]
                    and r["frame"] == t
                    and np.array_equal(truth[t], r["truth"])
                )
                assert len(set(r["ids"])) == len(r["ids"]) == len(r["pred"])
            episodes.append(
                dict(
                    method=k, id=j["episode_id"], env=j["environment"], **evaluate(seq)
                )
            )
        scores.append(dict(method=k, **summarize(list(L))))
        print(k, scores[-1]["RMSE"], scores[-1]["F1"], flush=True)
        for t, R in enumerate(zip(*L, strict=True)):
            frames.append(
                dict(method=k, t=t, **evaluate([dict(r, frame=0) for r in R]))
            )
        for ref in ["B1"] + (["B7", "Mean"] if k == "Gate" else []):
            if ref != k:
                pairs.append(dict(method=k, ref=ref, **paired(alg[ref], L)))
    for name, rows in [
        ("scores", scores),
        ("frames", frames),
        ("paired", pairs),
        ("episodes", episodes),
    ]:
        write(name, rows)


if __name__ == "__main__":
    main()
