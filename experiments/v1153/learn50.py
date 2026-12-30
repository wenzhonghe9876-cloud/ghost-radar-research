from front50 import *
from radar_eval import evaluate


def data(s):
    return pickle.load(open(s + "50early.pkl", "rb"))


def sample(s):
    feats = []
    targets = []
    labels = []
    for j, L in data(s):
        for r in L:
            mm = matches(r)
            for k, f in enumerate(r["feat"]):
                feats.append(f)
                labels.append(k in mm)
                targets.append(
                    np.subtract(r["truth"][mm[k]], r["pred"][k])
                    if k in mm
                    else np.zeros(3)
                )
    return (
        torch.Tensor(np.stack(feats)),
        torch.Tensor(np.stack(targets)),
        torch.Tensor(labels),
    )


class Mix(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Sequential(nn.Linear(19, 24), nn.SiLU(), nn.Linear(24, 4))
        self.quality = nn.Sequential(nn.Linear(19 * 3, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x):
        d = x[:, :, ::5]
        b = x.abs() * x.new_tensor([6, 6, 0.1, 0.2, 1] * 3)
        z = torch.cat(
            [
                b,
                6 * (d - d.roll(1, -1)).abs(),
                torch.eye(3, device=x.device)[None, :, -1:].expand(len(x), -1, -1),
            ],
            -1,
        ).clamp_max(6)
        w = self.w(z).softmax(-1)
        return (w[:, :, :3] * d.clamp(-0.6, 0.6)).sum(2), self.quality(
            z.flatten(1)
        ).flatten()


def model(seed=50):
    n = Mix()
    n.load_state_dict(torch.load(f"mix{seed}.pt", weights_only=True))
    return n.eval()


def fit():
    x, y, m = sample("train")
    a, b, c = sample("val")
    for X, Y, M in [(x, y, m), (a, b, c)]:
        print(
            len(X),
            M.sum(),
            [
                (Y[M.bool()] - d[M.bool()]).square().sum(1).mean().sqrt().item()
                for d in [0 * Y, *X[:, :, ::5].clamp(-0.6, 0.6).unbind(2)]
            ],
            flush=True,
        )
    for seed in (50, 51, 52):
        torch.manual_seed(seed)
        n = Mix()
        opt = torch.optim.AdamW(n.parameters(), lr=0.005)
        best = 1e9
        for ep in range(25):
            for i in torch.randperm(len(y)).split(256):
                d, q = n(x[i])
                loss = 100 * (
                    (d - y[i]).square().sum(1) * m[i]
                ).mean() + nn.functional.binary_cross_entropy_with_logits(q, m[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                d, q = n(a)
                rmse = (d - b)[c.bool()].square().sum(1).mean().sqrt().item()
                score = (
                    rmse
                    + 0.02 * nn.functional.binary_cross_entropy_with_logits(q, c).item()
                )
                if score < best:
                    best = score
                    info = ep, rmse
                    torch.save(n.state_dict(), f"mix{seed}.pt")
        print(seed, info, flush=True)


if __name__ == "__main__":
    fit()
