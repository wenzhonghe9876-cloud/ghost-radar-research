import torch, numpy as np
from thesis114 import dbscan_labels


def separate(points, mask, b):
    i, j = mask.nonzero(as_tuple=True)
    if not len(i):
        return []
    xyz = points[i, j, :3]
    lab = dbscan_labels(xyz, 7, 3).numpy()
    groups = []
    stations = i.numpy()
    z = xyz.numpy()
    for idx in np.unique(lab):
        if idx < 0:
            continue
        left = np.flatnonzero(lab == idx)
        while len(left) >= 3:
            bs = np.unique(stations[left])
            if len(bs) < 2:
                break
            if len(bs) == len(left):
                sel = left
            else:
                # Deduplicate around each possible center. Prefer the tightest multi-station consensus.
                seeds = z[left]
                dist = np.linalg.norm(seeds[:, None] - seeds[None], axis=2)
                picks = []
                for k in bs:
                    ix = np.flatnonzero(stations[left] == k)
                    picks.append(left[ix[dist[:, ix].argmin(1)]])
                ix = np.stack(picks, 1)
                residual = z[ix] - z[ix].mean(1, keepdims=True)
                sel = ix[np.sum(residual**2, (1, 2)).argmin()]
            center = z[sel].mean(0)
            if np.all(center >= 0) and np.all(center <= [300, 300, 90]):
                groups.append(dict(rows=points[i[sel], j[sel]], stations=i[sel]))
            left = left[~np.isin(left, sel)]
    return groups
