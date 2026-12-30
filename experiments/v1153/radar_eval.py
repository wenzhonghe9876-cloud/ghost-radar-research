"""python radar_eval.py [frames.jsonl]   Requires numpy, scipy.
Each line: {"episode":1,"frame":0,"truth":[[0,0,0]],"pred":[[1,0,0]]}
One line per frame including empty sets, contiguous frames starting at zero.
The caller must check the frame inventory against the dataset manifest.
"""

import json, sys
import numpy as np
from scipy.optimize import linear_sum_assignment


def xyz(x):
    a = np.asarray(x, float)
    if a.shape == (0,):
        return np.empty((0, 3))
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("expected finite Nx3 positions in metres")
    return a


def frame(truth, pred, c=5.0, tau=2.0):
    a, b = xyz(truth), xyz(pred)
    if not (0 < c < np.inf and 0 < tau < np.inf):
        raise ValueError("invalid threshold")
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    n, m = d.shape
    i, j = linear_sum_assignment(np.minimum(d, c) ** 2)
    good = d[i, j] < c
    loc = float((d[i[good], j[good]] ** 2).sum())
    miss = (n - int(good.sum())) * c * c / 2
    false = (m - int(good.sum())) * c * c / 2
    # A forbidden edge costs more than all possible valid edges together.
    i, j = linear_sum_assignment(np.where(d <= tau, d / tau, min(n, m) + 1.0))
    e = d[i, j][d[i, j] <= tau]
    return [loc, miss, false, len(e), n - len(e), m - len(e), float(e @ e)]


def evaluate(rows, c=5.0, tau=2.0):
    total = np.zeros(7)
    counts = {}
    for r in rows:
        ep = r["episode"]
        if r["frame"] != counts.get(ep, 0):
            raise ValueError("missing, repeated or unordered frame")
        counts[ep] = r["frame"] + 1
        total += frame(r["truth"], r["pred"], c, tau)
    k = sum(counts.values())
    if not k:
        raise ValueError("empty input")
    l, m, f, t, fn, fp, se = total.tolist()
    return dict(
        frames=k,
        episodes=len(counts),
        c=c,
        tau=tau,
        rms_gospa=((l + m + f) / k) ** 0.5,
        loc2=l / k,
        miss2=m / k,
        false2=f / k,
        TP=t,
        FN=fn,
        FP=fp,
        RMSE=(se / t) ** 0.5 if t else None,
        F1=2 * t / (2 * t + fn + fp) if 2 * t + fn + fp else None,
        recall=t / (t + fn) if t + fn else None,
        precision=t / (t + fp) if t + fp else None,
    )


def test():
    a = [[0, 0, 0]]
    for name, x, y, expect in [
        ("empty", [], [], [0] * 7),
        ("perfect", a, a, [0, 0, 0, 1, 0, 0, 0]),
        ("miss", a, [], [0, 12.5, 0, 0, 1, 0, 0]),
        ("false", [], a, [0, 0, 12.5, 0, 0, 1, 0]),
        ("duplicate", a, a + a, [0, 0, 12.5, 1, 0, 1, 0]),
        ("one metre", a, [[1, 0, 0]], [1, 0, 0, 1, 0, 0, 1]),
        ("cutoff", a, [[5, 0, 0]], [0, 12.5, 12.5, 0, 1, 1, 0]),
        ("mirror", a, [[20, 0, 0]], [0, 12.5, 12.5, 0, 1, 1, 0]),
        ("cross", a + [[3, 0, 0]], [[3, 0, 0]] + a, [0, 0, 0, 2, 0, 0, 0]),
        ("inclusive", a, [[2, 0, 0]], [4, 0, 0, 1, 0, 0, 4]),
    ]:
        np.testing.assert_allclose(frame(x, y), expect)
        print("PASS", name)
    for y in ([[1, 2]], [[0, 0, np.nan]]):
        try:
            frame(a, y)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("PASS invalid shape and NaN")
    for name, p in [("A", [[1, 0, 0], [11, 0, 0]]), ("B", a)]:
        print(
            name, evaluate([dict(episode=0, frame=0, truth=a + [[10, 0, 0]], pred=p)])
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    else:
        with open(sys.argv[1], encoding="utf8") as stream:
            print(json.dumps(evaluate(map(json.loads, stream)), allow_nan=False))
