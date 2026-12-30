from front50 import *
from thesis114 import EKF
from multiprocessing import Pool


def run(item, std=(0.6, 0.03, 0.03, 1.2)):
    j, p, m, b, y = item
    tracker = EKF(torch.tensor(b), 0.05, geometry_only=True)
    rows = []
    for i in range(len(p)):
        z = torch.tensor(p[i])
        order = torch.arange(z.size(1)).expand(z.shape[:2])
        for k in range(6, -1, -1):
            order = order.gather(
                1, z[..., k].gather(1, order).argsort(dim=1, stable=True)
            )
        z = torch.nn.functional.pad(z, (0, 5))
        z[..., 8:] = torch.tensor(std)
        tr = tracker.step(
            z.gather(1, order[..., None].expand_as(z)),
            torch.tensor(m[i]).gather(1, order),
        )
        rows.append(
            dict(
                episode=j["episode_id"],
                frame=i,
                truth=y[i].tolist(),
                pred=[t["x"][:3].tolist() for t in tr],
                vel=[t["x"][3:].tolist() for t in tr],
                ids=[t["id"] for t in tr],
            )
        )
    return rows
