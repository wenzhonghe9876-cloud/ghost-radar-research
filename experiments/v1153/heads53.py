import torch, numpy as np, pickle, time, csv, json
from torch import nn
from pathlib import Path
from radar_eval import evaluate, xyz, linear_sum_assignment

torch.set_num_threads(1)


def matches(r):
    d = np.linalg.norm(xyz(r["truth"])[:, None] - xyz(r["pred"])[None], axis=2)
    i, j = linear_sum_assignment(np.where(d <= 2, d / 2, min(d.shape) + 1.0))
    return {int(v): int(u) for u, v in zip(i, j) if d[u, v] <= 2}


def step(r, h):
    X = []
    for idx, p, v in zip(r["ids"], r["pred"], r["vel"]):
        p = np.array(p)
        v = np.array(v)
        q = h.setdefault(idx, [])
        prev, w = q[-1][:2] if q else (p - 0.05 * v, v)
        q.append(
            (p, v, np.stack(((p - prev - 0.05 * w) * 10, (v - w) * 2, v * 0.05), 1))
        )
        if len(q) > 10:
            q.pop(0)
        X.append(np.stack([a[2] for a in [q[0]] * (10 - len(q)) + q], 1))
    return torch.tensor(np.array(X).reshape(-1, 3, 10, 3), dtype=torch.float32).clamp(
        -4, 4
    )


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(3, 12, 3, padding=1)
        self.lstm = nn.LSTM(12, 16, batch_first=True)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        a = x.reshape(-1, 10, 3)
        a = torch.cat([a, -a])
        z = self.conv(a.transpose(1, 2)).tanh().transpose(1, 2)
        y = self.head(self.lstm(z)[0][:, -1]).reshape(2, -1, 3)
        return 0.35 * torch.tanh(y[0] - y[1])


class GRUHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.GRU(3, 16, batch_first=True)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        a = x.reshape(-1, 10, 3)
        a = torch.cat([a, -a])
        z = a
        y = self.head(self.lstm(z)[0][:, -1]).reshape(2, -1, 3)
        return 0.35 * torch.tanh(y[0] - y[1])


def window(r, h):
    xs = []
    for i, p, v in zip(r["ids"], r["pred"], r["vel"]):
        p = np.asarray(p)
        v = np.asarray(v)
        prev, w, x, k = h.get(
            i, (p - 0.05 * v, v, np.zeros((3, 16, 4), np.float32), r["frame"] - 1)
        )
        if k != r["frame"] - 1:
            prev, w, x = p - 0.05 * v, v, np.zeros_like(x)
        x = np.roll(x, -1, axis=1)
        x[:, -1, :3] = np.stack(
            ((p - prev - 0.05 * w) * 10, (v - w) * 2, v * 0.05), 1
        ).clip(-4, 4)
        x[:, -1, 3] = 1
        h[i] = p, v, x, r["frame"]
        xs.append(x)
    for i in list(h):
        if h[i][-1] != r["frame"]:
            del h[i]
    return torch.from_numpy(np.asarray(xs, dtype=np.float32).reshape(-1, 3, 16, 4))


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, 12, 3, padding=1)
        self.mem = nn.LSTM(12, 16, batch_first=True)
        self.read = nn.Linear(16, 1, bias=False)
        self.gate = nn.Linear(32, 3)

    def forward(self, x, fixed=False):
        a = x.reshape(-1, 16, 4)
        z = torch.cat([a, torch.cat([-a[:, :, :3], a[:, :, 3:]], 2)])

        def enc(u):
            f = self.conv(u.transpose(1, 2)).tanh().transpose(1, 2)
            return self.mem(f)[0][:, -1].reshape(2, -1, 16)

        s, l = enc(z[:, -4:]), enc(z)
        w = self.gate(torch.cat([s, l], 2).mean(0)).softmax(-1)
        if fixed:
            w = torch.full_like(w, 0.5)
        v = torch.cat([self.read(s), self.read(l)], 2)
        return (0.35 * ((v[0] - v[1]).tanh() * w[:, :2]).sum(1)).reshape(-1, 3)


def load_rows(tag):
    return pickle.loads(Path(tag + "53.pkl").read_bytes())


def examples(tag, features):
    xs, ys = [], []
    for seq in load_rows(tag):
        h = {}
        for r in seq:
            a = features(r, h)
            for j, i in matches(r).items():
                xs.append(a[j])
                ys.append(np.subtract(r["truth"][i], r["pred"][j]))
    return torch.stack(xs), torch.tensor(np.array(ys), dtype=torch.float32)


def train():
    for features, models in [
        (step, {"B4": GRUHead, "B5": Head}),
        (window, {"B6": Dual}),
    ]:
        x, y = examples("train", features)
        a, b = examples("val", features)
        if features is step:
            z = x.reshape(-1, 30)
            torch.save(
                torch.linalg.solve(z.T @ z + 10 * torch.eye(30), z.T @ y.flatten()),
                "B3.pt",
            )
        for name, cls in models.items():
            torch.manual_seed(53)
            net = cls()
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            best = float("inf")
            for epoch in range(16):
                for i in torch.randperm(len(x)).split(256):
                    loss = nn.functional.smooth_l1_loss(net(x[i]), y[i], beta=0.12)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    score = (net(a) - b).square().sum(-1).mean().sqrt().item()
                    if score < best:
                        best = score
                        torch.save(net.state_dict(), name + ".pt")
            print(name, len(y), best, flush=True)


if __name__ == "__main__":
    train()
