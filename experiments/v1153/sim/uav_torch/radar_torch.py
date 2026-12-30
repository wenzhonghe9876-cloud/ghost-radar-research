"""Tensor-only radar equation, point observations, grids and torch.fft.
Angle observations are synthetic noisy rays, not an 8x8-array estimator.
"""

import math
import torch
from config import C
from tensor_utils import uniform, normal


def _gather_paths(x, index):
    return (
        x.gather(3, index[..., None].expand(*index.shape, x.shape[-1]))
        if x.ndim == 5
        else x.gather(3, index)
    )


def build_paths(scene, frame_ids):
    cfg = scene.config
    t = frame_ids.float() * cfg.dt
    g = scene.geometry(t)
    F, B, K, Q = g["distance"].shape
    power = (
        scene.rcs[None, None, :, None] * g["gain"].abs().square() / g["distance"].pow(4)
    )
    score = torch.where(g["valid"], power, torch.full_like(power, -1))
    # Direct path retained even when a ghost is stronger.
    count = min(cfg.max_paths, Q)
    idx = (
        torch.cat(
            [
                torch.zeros((F, B, K, 1), device=t.device, dtype=torch.long),
                score[..., 1:].topk(count - 1, dim=-1).indices + 1,
            ],
            -1,
        )
        if count > 1
        else torch.zeros((F, B, K, 1), device=t.device, dtype=torch.long)
    )
    p = {k: _gather_paths(v, idx).flatten(2, 3) for k, v in g.items()}
    p["power"] = _gather_paths(power, idx).flatten(2, 3)
    p["target_id"] = (
        torch.arange(K, device=t.device)[None, None, :, None]
        .expand(F, B, K, count)
        .flatten(2, 3)
    )
    p["path_id"] = idx.flatten(2, 3)
    p["order"] = scene.orders[idx].flatten(2, 3)
    p["sequence"] = scene.sequence[idx].flatten(2, 3)
    p["class"] = torch.where(p["order"] == 0, 1, 2)
    truth_pos = scene.positions(t)
    eps = 0.01
    truth_vel = (scene.positions(t + eps) - scene.positions(t - eps)) / (2 * eps)
    p["truth_pos"] = (
        truth_pos[:, None, :, None, :].expand(F, B, K, count, 3).flatten(2, 3)
    )
    p["truth_vel"] = (
        truth_vel[:, None, :, None, :].expand(F, B, K, count, 3).flatten(2, 3)
    )
    for name in ("rcs", "rpm", "rotor_radius", "blades"):
        p[name] = (
            getattr(scene, name)[None, None, :, None]
            .expand(F, B, K, count)
            .flatten(2, 3)
            .float()
        )
    # Persistent synthetic moving clutter objects with independent seed-fixed states.
    n = scene.clutter_count
    if n:
        zero = torch.zeros(1, device=t.device, dtype=torch.long)
        cp = uniform(zero, (n, 3), scene.seed, 70)[0] * torch.tensor(
            [280.0, 280.0, 25.0], device=t.device
        ) + torch.tensor([10.0, 10.0, 1.0], device=t.device)
        cv = (uniform(zero, (n, 3), scene.seed, 71)[0] - 0.5) * torch.tensor(
            [20.0, 20.0, 0.0], device=t.device
        )

        # Smooth reflecting boundary via triangular wave, derivative by finite differences.
        def clutter_at(ts):
            raw = cp[None, :, :] + ts[:, None, None] * cv[None, :, :]
            xy = 300 - torch.abs((raw[..., :2] % (600)) - 300)
            return torch.cat([xy, raw[..., 2:]], -1)

        pos = clutter_at(t)
        vel = (clutter_at(t + eps) - clutter_at(t - eps)) / (2 * eps)
        image = pos[:, None, :, :].expand(F, B, n, 3)
        iv = vel[:, None, :, :].expand_as(image)
        d = image - scene.bs[None, :, None, :]
        r = d.norm(dim=-1).clamp_min(0.1)
        scal = torch.ones_like(r)
        rcs = 0.02 * scal
        clutter = dict(
            image=image,
            image_velocity=iv,
            distance=r,
            radial=(d * iv).sum(-1) / r,
            gain=scal.to(torch.complex64),
            valid=scal.bool(),
            incidence=scal * 0,
            power=rcs / r.pow(4),
            target_id=(scal * -1).long(),
            path_id=(scal * -1).long(),
            order=(scal * 0).long(),
            sequence=torch.full((*r.shape, 3), -1, device=t.device, dtype=torch.long),
            **{"class": (scal * 3).long()},
            truth_pos=image,
            truth_vel=iv,
            rcs=rcs,
            rpm=scal * 0,
            rotor_radius=scal * 0,
            blades=scal * 0
        )
        p = {k: torch.cat([v, clutter[k]], dim=2) for k, v in p.items()}
    # Remove any class-from-slot shortcut. Labels and points share the same permutation.
    P = p["distance"].shape[-1]
    perm = uniform(frame_ids, (B, P), scene.seed, 72).argsort(-1)
    for key, value in p.items():
        p[key] = (
            value.gather(2, perm[..., None].expand(*perm.shape, value.shape[-1]))
            if value.ndim == 4
            else value.gather(2, perm)
        )
    p["snr"] = scene.snr_ref + 10 * torch.log10(
        (p["power"] / (0.1 / 200**4)).clamp_min(1e-20)
    )
    p["in_range"] = p["valid"] & (p["distance"] > 0) & (p["distance"] < cfg.max_range)
    p["truth_state"] = torch.cat([truth_pos, truth_vel], -1)
    return p


def render_rd(p, scene, frame_ids):
    cfg = scene.config
    F, B, P = p["distance"].shape
    device = frame_ids.device
    H, W = cfg.range_bins, cfg.n_chirps
    phase = (4 * math.pi * p["distance"].double() / cfg.wavelength).remainder(
        2 * math.pi
    ).float() + torch.angle(p["gain"])
    amplitude = 10 ** (p["snr"].clamp(-80, 60) / 20) * p["in_range"]
    fd = 2 * p["radial"] / cfg.wavelength
    if cfg.mode == "rd":
        rd = torch.complex(
            normal(frame_ids, (B, H * W), scene.seed, 20),
            normal(frame_ids, (B, H * W), scene.seed, 21),
        ) / math.sqrt(2)
        ri = p["distance"] / cfg.max_range * H
        # Nyquist wrapping is real Doppler ambiguity, not silently clipped velocity.
        di = ((p["radial"] + cfg.vmax) % (2 * cfg.vmax)) / (2 * cfg.vmax) * W
        amp = torch.polar(amplitude, phase)
        for dr in range(-2, 3):
            for dv in range(-2, 3):
                ir = ri.floor().long() + dr
                iv = di.floor().long() + dv
                weight = torch.exp(-0.5 * ((ir - ri).square() + (iv - di).square()))
                good = (ir >= 0) & (ir < H)
                idx = ir.clamp(0, H - 1) * W + iv.remainder(W)
                rd.scatter_add_(2, idx, amp * weight * good)
        return rd.reshape(F, B, H, W)
    # IF mode: tile sensors and paths; no [F,B,P,chirps,fast] global tensor.
    N = cfg.n_fast
    sensors = F * B
    # Integer frame-sensor keys make noise independent of sensor tiling.
    noise_keys = (
        frame_ids[:, None] * B + torch.arange(B, device=device)[None, :]
    ).flatten()
    out = torch.empty((sensors, H, W), device=device, dtype=torch.complex64)
    fast = torch.arange(N, device=device) / cfg.fs
    slow = torch.arange(W, device=device) * cfg.chirp
    win = (
        torch.hann_window(W, periodic=False, device=device)[:, None]
        * torch.hann_window(N, periodic=False, device=device)[None, :]
    )
    flat = {
        k: v.reshape(sensors, P)
        for k, v in {
            "amp": amplitude,
            "phase": phase,
            "fd": fd,
            "r": p["distance"],
            "rpm": p["rpm"],
            "rotor_radius": p["rotor_radius"],
            "blades": p["blades"],
        }.items()
    }
    ray = p["image"] - scene.bs[None, :, None, :]
    projection = ray[..., :2].norm(dim=-1) / ray.norm(dim=-1).clamp_min(0.1)
    projection = projection.reshape(sensors, P)
    # Output samples interpolate the native positive-range FFT half spectrum.
    native_step = C / (2 * cfg.bandwidth)
    q = torch.arange(H, device=device) * cfg.max_range / H / native_step
    left = q.floor().long().clamp(0, N // 2 - 2)
    frac = (q - left).clamp(0, 1)
    for a in range(0, sensors, cfg.sensor_tile):
        z = min(sensors, a + cfg.sensor_tile)
        keys = noise_keys[a:z]
        signal = torch.complex(
            normal(keys, (W, N), scene.seed, 30), normal(keys, (W, N), scene.seed, 31)
        ) / math.sqrt(2)
        for j in range(0, P, cfg.path_tile):
            stop = min(P, j + cfg.path_tile)
            amp = flat["amp"][a:z, j:stop]
            doppler = flat["fd"][a:z, j:stop]
            beat = 2 * cfg.slope * flat["r"][a:z, j:stop] / C + doppler
            arg = (
                2
                * math.pi
                * (
                    doppler[:, :, None, None] * slow[None, None, :, None]
                    + beat[:, :, None, None] * fast[None, None, None, :]
                )
                + flat["phase"][a:z, j:stop, None, None]
            )
            wave = torch.polar(torch.ones_like(arg), arg)
            if cfg.micro_doppler:
                beta = (
                    4
                    * math.pi
                    * flat["rotor_radius"][a:z, j:stop]
                    * projection[a:z, j:stop]
                    / cfg.wavelength
                )
                rotor_phase = 2 * math.pi * flat["rpm"][a:z, j:stop] / 60
                # Rotating point scatterers, one per blade, sampled in slow time.
                micro = torch.zeros(
                    (*amp.shape, W), device=device, dtype=torch.complex64
                )
                blades = flat["blades"][a:z, j:stop]
                for blade in range(4):
                    absolute_slow = (
                        frame_ids[:, None].expand(F, B).reshape(-1)[a:z].float()
                        * cfg.dt
                    )[:, None, None] + slow
                    rotor_arg = (
                        rotor_phase[:, :, None] * absolute_slow
                        + 2 * math.pi * blade / blades.clamp_min(1)[:, :, None]
                    )
                    micro += (
                        torch.polar(
                            torch.ones_like(rotor_arg),
                            beta[:, :, None] * torch.sin(rotor_arg),
                        )
                        * (blades > blade)[:, :, None]
                    )
                modulation = 1 + 0.12 * micro / blades.clamp_min(1)[:, :, None]
                wave *= modulation[:, :, :, None]
            signal += (amp[:, :, None, None] * wave).sum(1)
        # Normalize white noise output variance, not absolute watts.
        spec = (
            torch.fft.fftshift(torch.fft.fft2(signal * win), dim=-2)[..., : N // 2]
            / win.square().sum().sqrt()
        )
        selected = spec[..., left] * (1 - frac) + spec[..., left + 1] * frac
        out[a:z] = selected.transpose(-1, -2)
    return out.reshape(F, B, H, W)


def grid_from_paths(p, cfg):
    F, B, P = p["distance"].shape
    G = cfg.grid_size
    pos = p["image"]
    ix = (pos[..., 0] / cfg.cell).floor().long()
    iy = (pos[..., 1] / cfg.cell).floor().long()
    good = p["valid"] & (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
    huge = 4 * P + 1
    # Class priority true(1), ghost(2), clutter(3), tie by path slot.
    score = p["class"] * P + torch.arange(P, device=pos.device)[None, None, :]
    score = torch.where(good, score, huge)
    winners = torch.full((F, B, G * G), huge, device=pos.device, dtype=torch.long)
    winners.scatter_reduce_(
        2,
        (iy.clamp(0, G - 1) * G + ix.clamp(0, G - 1)),
        score,
        reduce="amin",
        include_self=True,
    )
    occupied = winners != huge
    classes = torch.where(occupied, winners // P, 0).to(torch.uint8).reshape(F, B, G, G)
    owner = torch.where(occupied, winners % P, -1).to(torch.int16).reshape(F, B, G, G)
    return classes, owner


@torch.no_grad()
def generate_chunk(scene, start=0, frames=8):
    cfg = scene.config
    ids = torch.arange(start, start + frames, device=scene.device, dtype=torch.long)
    p = build_paths(scene, ids)
    F, B, P = p["distance"].shape
    delta = p["image"] - scene.bs[None, :, None, :]
    r = p["distance"]
    az = torch.atan2(delta[..., 1], delta[..., 0])
    el = torch.atan2(delta[..., 2], delta[..., :2].norm(dim=-1))
    ratio = 10 ** (p["snr"].clamp(-30, 60) / 10)
    std_r = (0.5 / ratio.sqrt()).clamp(0.15, 5)
    std_a = torch.full_like(r, math.radians(cfg.angle_std_deg))
    std_v = torch.full_like(r, 0.25)
    std = torch.stack([std_r, std_a, std_a, std_v], -1)
    # Measured velocity is aliased at PRF, labels retain unaliased physical velocity.
    vr = (p["radial"] + cfg.vmax).remainder(2 * cfg.vmax) - cfg.vmax
    z = torch.stack([r, az, el, vr], -1) + std * normal(ids, (B, P, 4), scene.seed, 2)
    probability = torch.sigmoid((p["snr"] - cfg.detection_snr_db) / 2)
    detected = (
        p["in_range"]
        & (uniform(ids, (B, P), scene.seed, 3) < probability)
        & (z[..., 0] > 0)
        & (z[..., 0] < cfg.max_range)
    )
    xyz = scene.bs[None, :, None, :] + z[..., :1] * torch.stack(
        [
            z[..., 2].cos() * z[..., 1].cos(),
            z[..., 2].cos() * z[..., 1].sin(),
            z[..., 2].sin(),
        ],
        -1,
    )
    points = torch.cat([xyz, z, p["snr"][..., None], std], -1)
    points = torch.where(detected[..., None], points, 0.0)
    weights = detected.float()
    count = weights.sum(-1).clamp_min(1)

    def avg(v):
        return (v * weights).sum(-1) / count

    phys = torch.stack(
        [
            avg(p["snr"]),
            avg(z[..., 0]),
            avg(z[..., 3]),
            avg(z[..., 1].abs()),
            avg((p["snr"] < 8).float()),
            avg((z[..., 3].abs() < 0.5).float()),
            weights.sum(-1),
        ],
        -1,
    )
    labels = torch.cat(
        [
            p["class"][..., None],
            p["target_id"][..., None],
            p["path_id"][..., None],
            p["order"][..., None],
            p["image"],
            p["truth_pos"],
            p["truth_vel"],
            (2 * r)[..., None],
            p["power"][..., None],
            (2 * p["radial"] / cfg.wavelength)[..., None],
            p["incidence"][..., None],
            p["rcs"][..., None],
            p["snr"][..., None],
            p["image_velocity"],
            p["sequence"],
            (p["radial"].abs() >= cfg.vmax)[..., None],
        ],
        -1,
    ).float()
    labels = torch.where(p["valid"][..., None], labels, 0.0)
    rd = render_rd(p, scene, ids)
    grid, owner = grid_from_paths(p, cfg)
    return dict(
        rd_data=torch.stack([rd.real, rd.imag], dim=2),
        point_cloud=points,
        point_mask=detected,
        phys_state=phys,
        labels=labels,
        label_mask=p["valid"],
        grid_labels=grid,
        grid_owner=owner,
        truth_state=p["truth_state"],
        target_mask=torch.ones((F, scene.K), device=scene.device, dtype=torch.bool),
        bs_positions=scene.bs[None, :, :].expand(F, -1, -1).contiguous(),
        bs_mask=torch.ones((F, B), device=scene.device, dtype=torch.bool),
        time=ids.float() * cfg.dt,
        frame_id=ids,
    )
