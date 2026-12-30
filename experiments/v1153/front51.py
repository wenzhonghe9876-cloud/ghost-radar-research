import numpy as np, torch, h5py, time, json, pickle
from pathlib import Path
from torch import nn
from split51 import separate
from scipy.optimize import linear_sum_assignment
from radar_eval import xyz

torch.set_num_threads(1)


def observations(p, m, b, raw):
    order = torch.arange(p.size(1)).expand(p.shape[:2])
    for j in range(6, -1, -1):
        order = order.gather(1, p[..., j].gather(1, order).argsort(dim=1, stable=True))
    groups = separate(p.gather(1, order[..., None].expand_as(p)), m.gather(1, order), b)
    out = []
    for g in groups:
        s = b[g["stations"]].numpy().astype(float)
        z = g["rows"].numpy().astype(float)
        c = z[:, :3].mean(0)
        I = np.eye(3)
        for _ in range(3):
            r = np.linalg.norm(c - s, axis=1).clip(0.1)
            u = (c - s) / r[:, None]
            P = u[:, :, None] * u[:, None, :]
            W = (
                P / 0.16**2
                + (I - P) / np.maximum(0.12, 0.00873 * r[:, None, None]) ** 2
            )
            A = W.sum(0)
            c += np.linalg.solve(
                A,
                (
                    u * ((z[:, 3] - r) / 0.16**2)[:, None]
                    + ((I - P) @ (z[:, :3] - c)[:, :, None])[:, :, 0]
                    / np.maximum(0.12, 0.00873 * r[:, None]) ** 2
                ).sum(0),
            )
        v = np.linalg.solve(u.T @ u + 0.012 * I, u.T @ z[:, 6]).clip(-18, 18)
        raw.append((s, z))
        out.append((c, v, np.linalg.inv(A).diagonal().clip(0.001, 4)))
    return out


class Stream:
    def __init__(self):
        self.active = {}
        self.counter = 0

    def step(self, obs):
        ids = list(self.active)
        used = {}
        if ids and obs:
            d = np.linalg.norm(
                np.array(
                    [self.active[i][-1][0] + 0.05 * self.active[i][-1][1] for i in ids]
                )[:, None]
                - np.array([o[0] for o in obs]),
                axis=2,
            )
            a, b = linear_sum_assignment(np.where(d < 5, d, 1e6))
            used = {j: ids[i] for i, j in zip(a, b) if d[i, j] < 5}
        state = {}
        out = []
        xs = []
        keys = []
        for j, o in enumerate(obs):
            if j not in used:
                self.counter += 1
            k = used.get(j, self.counter)
            h = state[k] = (self.active.get(k, []) + [o])[-10:]
            if len(h) < 2:
                continue
            p, v, var = np.array(h).transpose(1, 0, 2)
            # propagate earlier observations to now using integrated radial LS velocities
            q = p.copy()
            q[:-1] += np.cumsum((0.025 * (v[1:] + v[:-1]))[::-1], 0)[::-1]
            w = 1 / (var + (0.008 * np.arange(len(h))[::-1, None]) ** 2)
            anchor = np.average(q, axis=0, weights=w)
            x = np.zeros((3, 10, 5), np.float32)
            x[:, -len(h) :] = (
                np.stack(
                    [
                        (q - anchor) * 5,
                        (v - v.mean(0)) * 0.5,
                        v * 0.1,
                        var**0.5,
                        np.ones_like(p),
                    ],
                    2,
                )
                .transpose(1, 0, 2)
                .clip(-5, 5)
            )
            out.append(anchor)
            xs.append(x)
            keys.append(k)
        self.order = list(state)
        self.active = state
        return keys, xyz(out), np.array(xs, np.float32).reshape(-1, 3, 10, 5)


from heads53 import matches


def estimate(hist, anchor):
    # Range and radial-rate linearization about a constant-velocity path.
    s, z, t = map(
        np.concatenate,
        zip(
            *[
                (s, z, np.full(len(s), -0.05 * i))
                for i, (s, z, v) in enumerate(reversed(hist))
            ]
        ),
    )
    t = t[:, None]
    v0 = np.median([v for _, _, v in hist[-5:]], axis=0)
    p = anchor + v0 * t
    I = np.eye(3)
    for iteration in range(2):
        r = np.linalg.norm(p - s, axis=1, keepdims=True).clip(0.1)
        u = (p - s) / r
        proj = I - u[:, :, None] * u[:, None, :]
        A = np.concatenate([u, u * t, u * t * t * 0.5], 1) / 0.16
        y = ((z[:, 3:4] - r + (u * (p - anchor)).sum(1, keepdims=True)) / 0.16).ravel()
        B = np.concatenate([u * 0, u, u * t], 1) / 0.25
        q = z[:, 6] / 0.25
        C = proj / np.maximum(0.1, r * 0.00873)[:, :, None]
        H = np.concatenate(
            [C, C * t[:, :, None], C * (0.5 * t * t)[:, :, None]], 2
        ).reshape(-1, 9)
        a = (C @ (z[:, :3] - anchor)[:, :, None]).ravel()
        D = np.vstack([A, B, H])
        f = np.r_[y, q, a]
        if iteration:
            w = np.minimum(1, 2.5 / np.maximum(1e-6, np.abs(f - D @ x)))
        else:
            w = np.ones(len(f))
        M = D.T * w
        inv = np.linalg.inv(
            M @ D + np.diag([0.01] * 3 + [0.003] * 3 + [0.04, 0.04, 0.5])
        )
        x = inv @ (M @ f)
        p = anchor + x[:3] + t * x[3:6] + 0.5 * t * t * x[6:]
    return x, inv.diagonal()[:3] ** 0.5, np.minimum(10, np.abs(f - D @ x)).mean()


class Tracker:
    def __init__(self):
        self.front = Stream()
        self.hist = {}

    def step(self, p, m, b):
        raw = []
        obs = observations(p, m, b, raw)
        ids, pos, old = self.front.step(obs)
        self.hist = {
            k: (self.hist.get(k, []) + [(s, z, o[1])])[-24:]
            for k, (s, z), o in zip(self.front.order, raw, obs, strict=True)
        }
        features = []
        vel = []
        for k, a in zip(ids, pos):
            h = self.hist[k]
            f = []
            cache = {}
            for l in (6, 14, 24):
                size = min(l, len(h))
                if size not in cache:
                    cache[size] = estimate(h[-size:], a)
                x, std, res = cache[size]
                f.extend([x[:3], std, x[3:6], x[6:], np.full(3, res)])
            features.append(np.stack(f, 1))
            vel.append(f[7])
        return dict(
            ids=ids,
            pred=pos.tolist(),
            x=old,
            feat=np.array(features, np.float32).reshape(-1, 3, 15),
            vel=vel,
        )


def extract(item):
    j, p, m, b, y = item
    tr = Tracker()
    rows = []
    for i in range(len(y)):
        r = tr.step(torch.tensor(p[i]), torch.tensor(m[i]), torch.tensor(b))
        rows.append(dict(r, episode=j["episode_id"], frame=i, truth=y[i].tolist()))
    return j, rows
