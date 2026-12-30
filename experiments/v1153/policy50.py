from learn50 import *


def publish(r, d, q, history, threshold=0.3, coast=3):
    seen = set(r["ids"])
    out = {}
    for i, p, dx, v, prob in zip(r["ids"], r["pred"], d, r["vel"], q, strict=True):
        if prob >= threshold:
            out[i] = np.array(p) + dx
            history[i] = (out[i], v, 0)
        else:
            history.pop(i, None)
    for k, (p, v, t) in list(history.items()):
        if k in seen:
            continue
        pos = p + 0.05 * v
        if t >= coast or any(np.linalg.norm(z - pos) < 3 for z in out.values()):
            del history[k]
            continue
        out[k] = pos
        history[k] = (pos, v, t + 1)
    return dict(r, ids=list(out), pred=list(out.values()))


@torch.inference_mode()
def run(L, n):
    sizes = [len(r["ids"]) for r in L]
    x = torch.tensor(np.concatenate([r["feat"] for r in L]))
    d, q = n(x)
    return list(
        zip(
            L,
            np.split(d.numpy(), np.cumsum(sizes)[:-1]),
            np.split(q.sigmoid().numpy(), np.cumsum(sizes)[:-1]),
        )
    )
