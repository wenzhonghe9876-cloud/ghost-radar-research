"""Replay five complete sequences, one per environment, one frame per call."""

from suite53 import *
from front51 import Tracker
from reference50 import EKF
from radar_eval import test


@torch.inference_mode()
def check():
    test()
    net = model()
    head = Head()
    head.load_state_dict(torch.load("B5.pt", weights_only=True))
    gate = gate_net()
    gate.load_state_dict(torch.load("gate53.pt", weights_only=True))
    times = []
    for idx in range(0, 50, 10):
        j, p, m, b, _ = read("final50.pkl")[idx]
        aseq = load_rows("final")[idx]
        bseq = read("final51early.pkl")[idx][1]
        tracker = Tracker()
        ekf = EKF(torch.tensor(b), 0.05, geometry_only=True)
        hist, h = {}, {}
        state = Continuity(0.65)
        for t in range(len(p)):
            start = time.perf_counter()
            z = torch.tensor(p[t])
            order = torch.arange(z.size(1)).expand(z.shape[:2])
            for k in range(6, -1, -1):
                order = order.gather(
                    1, z[..., k].gather(1, order).argsort(dim=1, stable=True)
                )
            z = torch.nn.functional.pad(z, (0, 5))
            z[..., 8:] = torch.tensor([0.6, 0.03, 0.03, 1.2])
            tr = ekf.step(
                z.gather(1, order[..., None].expand_as(z)),
                torch.tensor(m[t]).gather(1, order),
            )
            a = dict(
                ids=[v["id"] for v in tr],
                pred=[v["x"][:3].tolist() for v in tr],
                vel=[v["x"][3:].tolist() for v in tr],
            )
            end = time.perf_counter()
            x = step(a, h)
            if len(x):
                assert torch.isfinite(head(x)).all()
            next_start = time.perf_counter()
            r = tracker.step(torch.tensor(p[t]), torch.tensor(m[t]), torch.tensor(b))
            d, q = net(torch.tensor(r["feat"]))
            prob = q.sigmoid().numpy()
            z = publish(r, d.numpy(), prob, hist, 0.1, 8)
            confidence = dict(zip(r["ids"], prob))
            raw = state.update(
                dict(z, reliability=[confidence.get(i, 0.0) for i in z["ids"]])
            )
            mid = time.perf_counter()
            result = fuse(a, raw, gate)
            finish = time.perf_counter()
            np.testing.assert_allclose(xyz(a["pred"]), xyz(aseq[t]["pred"]), atol=1e-5)
            np.testing.assert_allclose(r["feat"], bseq[t]["feat"], atol=1e-5)
            assert np.isfinite(xyz(result["pred"])).all()
            times.append(
                [
                    (end - start) * 1000,
                    (next_start - start) * 1000,
                    (mid - next_start) * 1000,
                    (end - start + finish - next_start) * 1000,
                ]
            )
    write(
        "latency",
        [
            dict(
                method=k,
                frames=len(v),
                p50=np.median(v),
                p95=np.percentile(v, 95),
                p99=np.percentile(v, 99),
                over50=sum(v > 50),
            )
            for k, v in zip(["B1", "B5", "B7", "Gate"], np.array(times).T)
        ],
    )


if __name__ == "__main__":
    check()
