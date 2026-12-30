"""Vectorized 3-D trajectories and finite planar reflection geometry, on CPU or CUDA."""

import itertools
import math
import torch
from config import LEVELS, TRAJECTORIES, Config


def stations(n, device):
    xy = [
        (0, 0),
        (300, 0),
        (150, 300),
        (0, 300),
        (300, 300),
        (150, 0),
        (0, 150),
        (300, 150),
        (75, 0),
        (225, 300),
        (0, 75),
        (300, 225),
    ]
    if n not in (3, 5, 8, 12):
        raise ValueError("BS count must be 3/5/8/12")
    return torch.tensor(
        [[x, y, 10] for x, y in xy[:n]], device=device, dtype=torch.float32
    )


class Scene:
    def __init__(
        self,
        level="S1",
        layout_seed=42,
        episode_seed=42,
        trajectory=0,
        duration=100.0,
        device="cpu",
        num_bs=None,
        num_targets=None,
        config=None,
    ):
        self.config = config or Config()
        self.config.validate()
        self.level = level
        self.layout_seed = int(layout_seed)
        self.seed = int(episode_seed)
        self.device = torch.device(device)
        self.duration = max(duration, 0.1)
        self.trajectory = int(trajectory)
        if self.duration > 200:
            raise ValueError(
                "Use episodes <=200 s; grow total dataset with more layouts/episodes"
            )
        spec = LEVELS[level]
        g = torch.Generator().manual_seed(episode_seed)

        def rand(shape, lo=0.0, hi=1.0):
            return (lo + (hi - lo) * torch.rand(shape, generator=g)).to(self.device)

        self.K = (
            int(num_targets)
            if num_targets
            else int(
                torch.randint(
                    spec["targets"][0], spec["targets"][1] + 1, (1,), generator=g
                )
            )
        )
        if not 1 <= self.K <= 8:
            raise ValueError("targets must be 1..8")
        n = num_bs or spec["bs"][layout_seed % len(spec["bs"])]
        self.bs = stations(n, self.device)
        self.B = n
        K = self.K
        self.kind = (torch.arange(K, device=self.device) + trajectory) % 4
        self.center = rand((K, 3))
        self.center[:, :2] = 140 + 20 * self.center[:, :2]
        self.center[:, 2] = 60 + 230 * self.center[:, 2]
        self.a = torch.where(
            self.kind == 0,
            rand((K,), 50, 200),
            torch.where(self.kind == 1, rand((K,), 20, 100), rand((K,), 30, 100)),
        )
        self.b = torch.where(self.kind == 0, rand((K,), 50, 200), rand((K,), 20, 80))
        self.speed = rand((K,), 2, 20)
        self.phase = rand((K,), 0, 2 * math.pi)
        self.period = rand((K,), 10, 60)
        self.r0 = rand((K,), 10, 50)
        # Constant growth, exactly r0+k*t. Reject infeasible growth by bounded sampling.
        self.growth = 0.1 + rand((K,)) * (
            torch.minimum(
                torch.full((K,), 2.0, device=self.device),
                (110 - self.r0) / self.duration,
            )
            - 0.1
        ).clamp_min(0)
        self.omega = rand((K,), 0.1, 1.0)
        self.rcs = rand((K,), 0.01, 1)
        self.rpm = rand((K,), 3000, 6000)
        self.blades = torch.randint(2, 5, (K,), generator=g).to(self.device)
        self.rotor_radius = rand((K,), 0.08, 0.2)
        self.sigma_p = rand((K,), 0.1, 2.0)
        self.sigma_v = rand((K,), 0.1, 1.0)
        self.event_start = rand((K,), 0.1, max(0.2, duration * 0.7))
        self.event_duration = rand((K,), 1, 5)
        self.event_amplitude = rand((K, 3), -3, 3)
        self.snr_ref = (
            float(self.config.snr_override)
            if self.config.snr_override is not None
            else float(rand((), *spec["snr"]).cpu())
        )
        self.max_order = spec["order"]
        self.clutter_count = spec["clutter"]
        self._planes(spec["walls"])
        self._sequences()

    def _planes(self, walls):
        g = torch.Generator().manual_seed(self.layout_seed)

        def rand(lo, hi):
            return lo + (hi - lo) * float(torch.rand((), generator=g))

        # A finite 600x600 m ground patch is used in all scenarios.
        origins = [[150.0, 150.0, 0.0]]
        normals = [[0.0, 0.0, 1.0]]
        us = [[1.0, 0.0, 0.0]]
        vs = [[0.0, 1.0, 0.0]]
        extents = [[300.0, 300.0]]
        velocities = [[0.0, 0.0, 0.0]]
        for i in range(walls):
            if self.level == "S2":
                angle = 0.0 if self.layout_seed % 2 == 0 else i * math.pi / 2
            else:
                angle = i * 2 * math.pi / max(walls, 1) + rand(-0.12, 0.12)
            n = [math.cos(angle), math.sin(angle), 0.0]
            tangent = [-n[1], n[0], 0.0]
            sign = (
                -1 if self.level == "S2" and i == 1 and self.layout_seed % 2 == 0 else 1
            )
            distance = rand(90, 145) * sign
            moving = self.level == "S4" and i == walls - 1
            height = 4.0 if moving else rand(220, 400)
            origins.append([150 + n[0] * distance, 150 + n[1] * distance, height / 2])
            normals.append(n)
            us.append(tangent)
            vs.append([0.0, 0.0, 1.0])
            extents.append([5.0 if moving else rand(80, 150), height / 2])
            speed = rand(5, 20) if moving else 0
            velocities.append([v * speed for v in tangent])

        def tensor(x):
            return torch.tensor(x, device=self.device, dtype=torch.float32)

        self.plane_p = tensor(origins)
        self.plane_n = tensor(normals)
        self.plane_u = tensor(us)
        self.plane_v = tensor(vs)
        self.plane_extent = tensor(extents)
        self.plane_vel = tensor(velocities)
        self.plane_eps = tensor([5.0] * len(origins))
        self.plane_rough = tensor([0.0001] * len(origins))
        self.M = len(origins)

    def _sequences(self):
        seqs = [()]
        for order in range(1, self.max_order + 1):
            seqs.extend(
                s
                for s in itertools.product(range(self.M), repeat=order)
                if all(a != b for a, b in zip(s, s[1:]))
            )
        self.sequence = torch.tensor(
            [list(s) + [-1] * (3 - len(s)) for s in seqs],
            device=self.device,
            dtype=torch.long,
        )
        self.orders = (self.sequence >= 0).sum(-1)
        self.Q = len(seqs)

    def positions(self, t):
        t = t[:, None]
        phase = self.phase[None, :]
        u = 2 * math.pi * t / self.period + phase
        a, b = self.a[None, :], self.b[None, :]
        perimeter = 2 * (a + b)
        d = (self.speed[None, :] * t + phase / (2 * math.pi) * perimeter) % perimeter
        rx = (
            torch.where(
                d < a,
                d,
                torch.where(
                    d < a + b, a, torch.where(d < 2 * a + b, 2 * a + b - d, 0.0)
                ),
            )
            - a / 2
        )
        ry = (
            torch.where(
                d < a,
                0.0,
                torch.where(
                    d < a + b, d - a, torch.where(d < 2 * a + b, b, 2 * (a + b) - d)
                ),
            )
            - b / 2
        )
        c = self.speed[None, :] / a * t + phase
        r = self.r0[None, :] + self.growth[None, :] * t
        s = self.omega[None, :] * t + phase
        xs = torch.stack([rx, a * torch.cos(c), a * torch.sin(u), r * torch.cos(s)], -1)
        ys = torch.stack(
            [ry, a * torch.sin(c), b * torch.sin(2 * u), r * torch.sin(s)], -1
        )
        index = self.kind[None, :, None].expand(len(t), -1, 1)
        xy = torch.cat([xs.gather(-1, index), ys.gather(-1, index)], -1)
        pos = self.center[None, :, :] + torch.cat(
            [xy, torch.zeros_like(xy[..., :1])], -1
        )
        # Band-limited position jitter; derivative scale sigma_v tied to sigma_p.
        freq = self.sigma_v / self.sigma_p.clamp_min(0.1)
        jitter = self.sigma_p[None, :, None] * torch.sin(
            t[:, :, None] * freq[None, :, None]
            + phase[:, :, None]
            + torch.tensor([0.0, 1.0, 2.0], device=t.device)
        )
        # Smooth maneuver lasting 1-5 s, zero displacement before/after the event.
        tau = ((t - self.event_start) / self.event_duration).clamp(0, 1)
        maneuver = (
            torch.sin(math.pi * tau).square()[:, :, None]
            * self.event_amplitude[None, :, :]
        )
        return pos + jitter + maneuver

    def images(self, t):
        pos = self.positions(t)
        image = pos[:, :, None, :].expand(-1, -1, self.Q, -1)
        result = [image]
        for step in range(3):
            idx = self.sequence[:, step].clamp_min(0)
            p = (
                self.plane_p[idx][None, :, :]
                + t[:, None, None] * self.plane_vel[idx][None, :, :]
            )
            n = self.plane_n[idx]
            mirrored = (
                image
                - 2
                * ((image - p[:, None, :, :]) * n[None, None, :, :]).sum(
                    -1, keepdim=True
                )
                * n[None, None, :, :]
            )
            image = torch.where(
                (self.sequence[:, step] >= 0)[None, None, :, None], mirrored, image
            )
            result.append(image)
        return result

    def geometry(self, t):
        """Return all finite valid rays [F,B,K,Q], images and power transfer on device."""
        F = len(t)
        images = self.images(t)
        image = images[-1]
        q = self.bs[None, :, None, None, :].expand(F, -1, self.K, self.Q, -1).clone()
        valid = torch.ones(
            (F, self.B, self.K, self.Q), device=self.device, dtype=torch.bool
        )
        gamma = torch.ones_like(valid, dtype=torch.complex64)
        incidence = torch.zeros_like(valid, dtype=torch.float32)
        for step in (2, 1, 0):
            idx = self.sequence[:, step].clamp_min(0)
            active = (self.sequence[:, step] >= 0)[None, None, None, :]
            origin = (
                self.plane_p[idx][None, :, :]
                + t[:, None, None] * self.plane_vel[idx][None, :, :]
            )
            n = self.plane_n[idx][None, None, None, :, :]
            p = origin[:, None, None, :, :]
            delta = images[step + 1][:, None, :, :, :] - q
            den = (delta * n).sum(-1)
            safe = torch.where(den.abs() > 1e-8, den, torch.ones_like(den))
            ratio = ((p - q) * n).sum(-1) / safe
            hit = q + ratio[..., None] * delta
            h = hit - p
            inside_u = (h * self.plane_u[idx][None, None, None, :, :]).sum(
                -1
            ).abs() <= self.plane_extent[idx, 0][None, None, None, :]
            inside_v = (h * self.plane_v[idx][None, None, None, :, :]).sum(
                -1
            ).abs() <= self.plane_extent[idx, 1][None, None, None, :]
            side1 = ((q - p) * n).sum(-1)
            side2 = ((images[step][:, None, :, :, :] - p) * n).sum(-1)
            ok = (
                (den.abs() > 1e-8)
                & (ratio > 1e-6)
                & (ratio < 1 - 1e-6)
                & inside_u
                & inside_v
                & (side1 * side2 > 0)
            )
            valid &= (~active) | ok
            ci = (den.abs() / delta.norm(dim=-1).clamp_min(1e-6)).clamp(0, 1)
            er = self.plane_eps[idx][None, None, None, :]
            rough = self.plane_rough[idx][None, None, None, :]
            root = torch.sqrt(er - 1 + ci.square())
            reflection = (ci - root) / (ci + root).clamp_min(1e-6)
            reflection *= torch.exp(
                -2 * (2 * math.pi * rough * ci / self.config.wavelength).square()
            )
            gamma *= torch.where(active, reflection, 1.0).to(torch.complex64)
            incidence = torch.where(active, torch.acos(ci), incidence)
            q = torch.where(active[..., None], hit, q)
        eps = 0.01
        imv = (self.images(t + eps)[-1] - self.images(t - eps)[-1]) / (2 * eps)
        delta = image[:, None, :, :, :] - self.bs[None, :, None, None, :]
        distance = delta.norm(dim=-1).clamp_min(0.01)
        radial = (delta * imv[:, None, :, :, :]).sum(-1) / distance
        return dict(
            image=image[:, None, :, :, :].expand(-1, self.B, -1, -1, -1),
            image_velocity=imv[:, None, :, :, :].expand(-1, self.B, -1, -1, -1),
            distance=distance,
            radial=radial,
            gain=gamma.square(),
            valid=valid,
            incidence=incidence,
        )

    def metadata(self):
        def array(x):
            return x.detach().cpu().tolist()

        return dict(
            level=self.level,
            layout_seed=self.layout_seed,
            episode_seed=self.seed,
            trajectory=TRAJECTORIES[self.trajectory],
            bs=array(self.bs),
            planes={
                k: array(getattr(self, k))
                for k in (
                    "plane_p",
                    "plane_n",
                    "plane_u",
                    "plane_v",
                    "plane_extent",
                    "plane_vel",
                )
            },
            targets={
                k: array(getattr(self, k))
                for k in (
                    "kind",
                    "center",
                    "a",
                    "b",
                    "speed",
                    "phase",
                    "period",
                    "r0",
                    "growth",
                    "omega",
                    "rcs",
                    "rpm",
                    "blades",
                    "rotor_radius",
                    "sigma_p",
                    "sigma_v",
                    "event_start",
                    "event_duration",
                    "event_amplitude",
                )
            },
            reference_snr_db=self.snr_ref,
            sequence_count=self.Q,
            max_order=self.max_order,
        )
