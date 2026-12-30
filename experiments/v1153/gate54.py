from suite53 import *
from generate50 import Flight, Config
from front51 import Tracker
from thesis114 import EKF
from scipy.spatial.distance import cdist


@torch.inference_mode()
def independent54(tag, alpha):
    n = model()
    out = []
    for job, seq in read(tag + "51early.pkl"):
        state = Continuity(alpha)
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


def panels(j):
    scene = Flight(
        j,
        Config(
            mode="rd", micro_doppler=False, sensor_tile=8, path_tile=4, max_paths=12
        ),
        "cpu",
    )
    return tuple(
        getattr(scene, "plane_" + k).numpy().astype(float)
        for k in ["p", "n", "u", "v", "extent"]
    )


def geometry(P, b, mapdata):
    if not len(P):
        return np.empty((0, 3))
    o, n, u, v, e = mapdata
    ray = P[:, None, None, :] - b[None, :, None, :]
    den = (ray * n).sum(-1)
    t = ((o - b[:, None]) * n).sum(-1) / np.where(abs(den) < 1e-8, np.inf, den)
    z = b[:, None] + t[..., None] * ray - o
    hit = (
        (t > 0)
        & (t < 1)
        & (abs((z * u).sum(-1)) < e[:, 0])
        & (abs((z * v).sum(-1)) < e[:, 1])
    )
    image = P[:, None] - 2 * ((P[:, None] - o) * n).sum(-1, keepdims=True) * n
    dist = cdist(image.reshape(-1, 3), P).reshape(len(P), len(o), len(P))
    dist[np.arange(len(P)), :, np.arange(len(P))] = np.inf
    pair = np.exp(-0.5 * (dist.min(-1) / 1.5) ** 2)
    return np.stack(
        [hit.any(2).mean(1), (pair * hit.mean(1)).max(1), (P[:, 2] < 0).astype(float)],
        1,
    )


class Conditional:
    def __init__(self, b, m):
        self.b = b
        self.m = m
        self.h = {}
        self.ttl = 0
        self.ekf = None

    def step(self, r, p, mask, force=False, variant="Gate54"):
        P = xyz(r["pred"])
        g = (
            np.zeros((len(P), 3))
            if variant == "MapOff"
            else geometry(P, self.b, self.m)
        )
        q = np.asarray(r["reliability"])
        trigger = force or np.any(
            ((q < 0.65) & (q > 0)) | ((g[:, 0] > 0.35) & (g[:, 2] == 0))
        )
        self.ttl = (
            0 if variant == "EKFOff" else (6 if trigger else max(self.ttl - 1, 0))
        )
        delta = np.zeros_like(P)
        available = np.zeros(len(P))
        if self.ttl:
            if self.ekf is None:
                self.ekf = EKF(torch.tensor(self.b), 0.05, geometry_only=True)
            z = torch.tensor(p)
            order = torch.arange(z.size(1)).expand(z.shape[:2])
            for k in range(6, -1, -1):
                order = order.gather(
                    1, z[..., k].gather(1, order).argsort(dim=1, stable=True)
                )
            z = torch.nn.functional.pad(z, (0, 5))
            z[..., 8:] = torch.tensor([0.6, 0.03, 0.03, 1.2])
            tr = self.ekf.step(
                z.gather(1, order[..., None].expand_as(z)),
                torch.tensor(mask).gather(1, order),
            )
            a = dict(
                pred=[x["x"][:3].tolist() for x in tr],
                vel=[x["x"][3:].tolist() for x in tr],
            )
            for i, d, _ in links(a, r):
                delta[i] = d
                available[i] = 1
        else:
            self.ekf = None
        history = {}
        prior = np.zeros_like(P)
        age = np.zeros(len(P))
        for i, key in enumerate(r["ids"]):
            h = self.h.get(key, [])
            if len(h) >= 3:
                t = np.arange(len(h), dtype=float)
                t -= t.mean()
                prior[i] = (
                    np.mean(h, 0)
                    + (len(h) + 1) / 2 * (t @ np.array(h)) / (t @ t)
                    - P[i]
                )
            history[key] = (h + [P[i]])[-8:]
            age[i] = len(h) / 8
        self.h = history
        feats = np.column_stack(
            [
                q,
                age,
                available,
                np.linalg.norm(prior, axis=1),
                np.linalg.norm(delta, axis=1),
                g,
            ]
        )
        return (
            feats.clip(0, 4),
            np.stack([prior.clip(-0.4, 0.4), delta.clip(-0.4, 0.4)], 1),
            int(self.ttl > 0),
        )


def gate():
    return nn.Sequential(nn.Linear(8, 20), nn.SiLU(), nn.Linear(20, 4))


def infer(net, x, d):
    y = net(x)
    return (y[:, :3].softmax(1)[:, 1:, None] * d).sum(1), y[:, 3]


def process(r, pack, net, cut, mode):
    x, d, _ = pack
    x = x.copy()
    if mode == "NoMap":
        x[:, 5:] = 0
    if mode == "NoEKF":
        x[:, [2, 4]] = 0
        d = d.copy()
        d[:, 1] = 0
    dp, s = infer(net, torch.Tensor(x), torch.Tensor(d))
    keep = s.sigmoid().detach().numpy() >= cut
    return dict(
        episode=r["episode"],
        frame=r["frame"],
        truth=r.get("truth", []),
        pred=(xyz(r["pred"]) + dp.detach().numpy())[keep].tolist(),
        ids=np.asarray(r["ids"])[keep].tolist(),
    )


def pack(tag, alpha=0.65):
    rows = independent54(tag, alpha)
    data = read(tag + "50.pkl")
    result = []
    for seq, (j, p, m, b, y) in zip(rows, data, strict=True):
        cond = Conditional(b, panels(j))
        L = []
        for t, r in enumerate(seq):
            assert j["episode_id"] == r["episode"] and np.array_equal(r["truth"], y[t])
            L.append(cond.step(r, p[t], m[t]))
        result.append(L)
    return rows, result


def fit(rows, packs):
    feats = []
    ds = []
    targets = []
    labels = []
    for A, B in zip(rows, packs):
        for r, (x, d, _) in zip(A, B):
            mm = matches(r)
            for i, f in enumerate(x):
                feats.append(f)
                ds.append(d[i])
                labels.append(float(i in mm))
                targets.append(
                    np.subtract(r["truth"][mm[i]], r["pred"][i])
                    if i in mm
                    else np.zeros(3)
                )
    x, d, y, l = [torch.Tensor(np.stack(a)) for a in (feats, ds, targets, labels)]
    torch.manual_seed(54)
    net = gate()
    opt = torch.optim.AdamW(net.parameters(), lr=0.012)
    for epoch in range(100):
        for i in torch.randperm(len(x)).split(256):
            dp, s = infer(net, x[i], d[i])
            loss = 40 * (
                (dp - y[i]).square().sum(1) * l[i]
            ).mean() + nn.functional.binary_cross_entropy_with_logits(s, l[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.inference_mode()
def apply(rows, packs, net, cut, mode="Gate54"):
    return [
        [process(r, z, net, cut, mode) for r, z in zip(A, B)]
        for A, B in zip(rows, packs)
    ]
