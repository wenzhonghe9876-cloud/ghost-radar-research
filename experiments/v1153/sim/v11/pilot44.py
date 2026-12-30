import argparse, fcntl, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import h5py
import torch

BASE = Path(__file__).resolve().parents[1] / "uav_torch"
sys.path.insert(0, str(BASE))
from config import Config, SCHEMA_VERSION
from scene_torch import Scene
from radar_torch import generate_chunk
from tensor_utils import cat_chunks

NAMES = ["rectangle", "circle", "figure8", "spiral", "combined"]
ENV = ["direct", "ground", "wall", "building", "mixed"]
GIB = 1024**3


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def plan(seed, small=False):
    jobs = []
    for part, size in zip(
        ["train", "val", "test", "ood"],
        [6, 2, 2, 2] if small else [21000, 4500, 4500, 3000],
    ):
        rng = random.Random(seed + len(jobs))

        def balanced(values):
            v = (list(values) * math.ceil(size / len(values)))[:size]
            rng.shuffle(v)
            return v

        targets = (
            balanced([1] * 6 + [2] * 5 + [3] * 4 + [5] * 3 + [8] * 2)
            if not small
            else [1, 2, 3, 5, 8, 1][:size]
        )
        for b, k, m, e in zip(
            balanced([3, 5, 8]), targets, balanced(range(5)), balanced(range(5))
        ):
            i = len(jobs)
            jobs.append(
                dict(
                    episode_id=i,
                    group_id=i,
                    split=part,
                    frames=20 if small else 200,
                    bs=b,
                    targets=k,
                    kind=m,
                    environment=ENV[e],
                    layout_seed=2 * i + seed,
                    episode_seed=2 * i + 1 + seed,
                )
            )
    if not small:
        groups = [
            [j for j in jobs if j["split"] == s]
            for s in ("train", "val", "test", "ood")
        ]
        jobs = [
            j
            for block in range(1500)
            for g, k in zip(groups, (14, 3, 3, 2))
            for j in g[block * k : (block + 1) * k]
        ]
    return jobs


class Flight(Scene):
    def __init__(self, j, cfg, device):
        self._kind = j["kind"]
        self.env = j["environment"]
        self.ood = j["split"] == "ood"
        level = {
            "direct": "S0",
            "ground": "S0",
            "wall": "S1",
            "building": "S2",
            "mixed": "S3",
        }[self.env]
        super().__init__(
            level,
            j["layout_seed"],
            j["episode_seed"],
            j["kind"] % 4,
            j["frames"] * cfg.dt,
            device,
            j["bs"],
            j["targets"],
            cfg,
        )
        self.kind.fill_(j["kind"])
        self.center[:, 2] = 10 + (self.center[:, 2] - 60) * 65 / 230
        self.a = 25 + self.a.remainder(42)
        self.b = 20 + self.b.remainder(35)
        self.speed = 3 + (self.speed - 2) * 0.82
        self.r0 = self.r0.clamp(18, 45)
        self.growth = self.growth.clamp(max=1.0)
        self.max_order = 1 if self.env != "mixed" else 2
        self._sequences()
        self.clutter_count = 4 if self.env == "mixed" else 0
        self.snr_ref = 10 + (j["episode_seed"] % 17) * 0.5
        g = torch.Generator().manual_seed(j["layout_seed"])
        self.bs[:, 2] = 1.5 + torch.rand(self.B, generator=g).to(device) * 5
        if self.ood:
            self.bs[:, :2] = 150 + (self.bs[:, :2] - 150) * 0.78
        if self.M > 1:
            self.plane_extent[1:, 0] *= 0.55 if self.ood else 0.8
            self.plane_extent[1:, 1] = 40.0
            self.plane_p[1:, 2] = 40.0

        # Reparameterize the planar curves by arclength once per episode.
        ticks = torch.arange(-2, j["frames"] + 3, device=self.device) * cfg.dt
        u = torch.linspace(-3.0, self.duration * 12 + 4, 8192, device=self.device)
        curve = self.raw_curve(u)
        ds = (curve[1:] - curve[:-1]).norm(dim=-1).cumsum(0)
        arc = torch.cat([torch.zeros_like(ds[:1]), ds])
        base = torch.maximum(arc[torch.searchsorted(u, 0.0)], self.speed * 0.11)
        goal = base + ticks[:, None] * self.speed
        require(goal.min() >= 0 and (goal[-1] < arc[-1]).all(), "curve too short")
        pos = torch.searchsorted(arc.T.contiguous(), goal.T.contiguous()).T.clamp(
            1, len(u) - 1
        )

        def pick(x, i):
            return x.gather(0, i)

        frac = (goal - pick(arc, pos - 1)) / (
            pick(arc, pos) - pick(arc, pos - 1)
        ).clamp_min(1e-8)
        xy = torch.stack(
            [
                pick(v, pos - 1) * (1 - frac) + pick(v, pos) * frac
                for v in curve.unbind(-1)
            ],
            -1,
        )
        self.samples = self.center[None] + torch.cat(
            [xy, 3 * (0.4 * ticks[:, None] + self.phase).sin().unsqueeze(-1)], -1
        )

    def positions(self, t):
        f = t / self.config.dt + 2
        i = f.floor().long().clamp(0, len(self.samples) - 2)
        return torch.lerp(self.samples[i], self.samples[i + 1], (f - i)[:, None, None])

    def raw_curve(self, t):
        t = t[:, None]
        speed = self.speed[None, :]
        a, b = self.a, self.b
        u = self.phase + speed * t / a
        # Smooth rectangular loop, circle, figure eight, expanding spiral, woven arc.
        q = self.phase + speed * t / (1.7 * torch.maximum(a, b))
        w = self.phase + speed * t / (a * a + 4 * b * b).sqrt()
        r = self.r0 + self.growth * t.clamp(max=self.duration)
        theta = self.phase + speed * t / (self.r0 + self.duration * self.growth)
        h = self.phase + speed * t / (a * 1.35)
        xy = [
            (a * torch.tanh(1.65 * q.cos()), b * torch.tanh(1.65 * q.sin())),
            (a * u.cos(), a * u.sin()),
            (a * w.sin(), b * (2 * w).sin()),
            (r * theta.cos(), r * theta.sin()),
            (a * (h.cos() + 0.1 * (3 * h).cos()), a * (h.sin() + 0.1 * (2 * h).sin())),
        ]
        x, y = xy[self.trajectory_kind]
        return torch.stack([x, y], -1)

    @property
    def trajectory_kind(self):
        return self._kind

    def geometry(self, t):
        d = super().geometry(t)
        seq = self.sequence
        if self.env == "direct":
            d["valid"][..., 1:] = False
        if self.env in ("wall", "building"):
            d["valid"] &= ~(seq == 0).any(-1)
        # Direct line segment intersects a finite vertical panel.
        p = self.positions(t)[:, None, :, :]
        origin = self.bs[None, :, None, :]
        ray = p - origin
        for k in range(1, self.M):
            n = self.plane_n[k]
            den = (ray * n).sum(-1)
            u = ((self.plane_p[k] - origin) * n).sum(-1) / torch.where(
                den.abs() > 1e-6, den, 1.0
            )
            delta = origin + u[..., None] * ray - self.plane_p[k]
            hit = (den.abs() > 1e-6) & (u > 0) & (u < 1)
            hit &= (delta * self.plane_u[k]).sum(-1).abs() <= self.plane_extent[k, 0]
            hit &= (delta * self.plane_v[k]).sum(-1).abs() <= self.plane_extent[k, 1]
            d["valid"][..., 0] &= ~hit
        return d
