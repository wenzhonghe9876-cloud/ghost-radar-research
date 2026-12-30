"""Shared SI-unit configuration. No NumPy in simulation/model code."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math

C = 299792458.0
SCHEMA_VERSION = "uav-torch-2.0"
TRAJECTORIES = ("rectangle", "circle", "figure8", "spiral")
LEVELS = {
    "S0": dict(bs=(3,), targets=(1, 4), snr=(15, 20), walls=0, order=1, clutter=0),
    "S1": dict(bs=(3, 5), targets=(2, 5), snr=(10, 20), walls=1, order=2, clutter=0),
    "S2": dict(bs=(5, 8), targets=(3, 6), snr=(5, 15), walls=2, order=2, clutter=4),
    "S3": dict(bs=(8, 12), targets=(4, 7), snr=(0, 10), walls=4, order=3, clutter=12),
    "S4": dict(bs=(12,), targets=(5, 8), snr=(-5, 10), walls=6, order=3, clutter=24),
}


@dataclass(frozen=True)
class Config:
    dt: float = 0.05
    area: float = 300.0
    cell: float = 2.0
    fc: float = 77e9
    bandwidth: float = 250e6
    chirp: float = 25e-6
    fs: float = 80e6
    n_chirps: int = 64
    range_bins: int = 256
    max_range: float = 550.0
    max_paths: int = 12  # per target and station, including direct path
    mode: str = "rd"  # rd: analytic coarse RD; if: actual beat signal + FFT
    micro_doppler: bool = True
    angle_std_deg: float = 0.5  # synthetic angle sensor, NOT array beamforming
    detection_snr_db: float = 0.0
    path_tile: int = 4  # bounds IF temporary allocation
    sensor_tile: int = 2
    snr_override: float | None = None

    @property
    def wavelength(self):
        return C / self.fc

    @property
    def slope(self):
        return self.bandwidth / self.chirp

    @property
    def n_fast(self):
        return int(round(self.fs * self.chirp))

    @property
    def rmax(self):
        return C * self.fs / (4 * self.slope)

    @property
    def vmax(self):
        return self.wavelength / (4 * self.chirp)

    @property
    def grid_size(self):
        return int(round(self.area / self.cell))

    def validate(self):
        if self.mode not in ("rd", "if"):
            raise ValueError("mode must be rd or if")
        if (
            min(self.dt, self.cell, self.fc, self.bandwidth, self.chirp, self.fs) > 0
            and 0 < self.max_range < self.rmax
        ):
            pass
        else:
            raise ValueError(f"Invalid parameters; Nyquist range is {self.rmax:.2f} m")
        if (
            min(
                self.n_chirps,
                self.range_bins,
                self.max_paths,
                self.path_tile,
                self.sensor_tile,
            )
            < 1
        ):
            raise ValueError("Nonpositive tensor sizes")
        if self.n_fast < 8 or self.n_chirps < 8 or self.range_bins < 8:
            raise ValueError("At least 8 fast samples, chirps and range bins required")
        if not math.isclose(self.grid_size * self.cell, self.area):
            raise ValueError("Grid must divide area")
        if self.area != 300 or self.cell != 2:
            raise ValueError("V3 schema fixes area=300 m, cell=2 m")

    def to_dict(self):
        return asdict(self)

    def fingerprint(self):
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode()
        ).hexdigest()[:16]


POINT_FIELDS = (
    "x",
    "y",
    "z",
    "range",
    "azimuth",
    "elevation",
    "radial_velocity",
    "snr_db",
    "std_range",
    "std_azimuth",
    "std_elevation",
    "std_radial_velocity",
)
# Per retained path, including paths that are not detected. point_mask selects actual observations.
LABEL_FIELDS = (
    "class",
    "target_id",
    "path_id",
    "order",
    "image_x",
    "image_y",
    "image_z",
    "true_x",
    "true_y",
    "true_z",
    "true_vx",
    "true_vy",
    "true_vz",
    "round_trip_length",
    "relative_power",
    "doppler_hz",
    "incidence_rad",
    "rcs",
    "snr_db",
    "image_vx",
    "image_vy",
    "image_vz",
    "reflector_0",
    "reflector_1",
    "reflector_2",
    "velocity_aliased",
)
PHYS_FIELDS = (
    "mean_snr",
    "mean_range",
    "mean_vr",
    "mean_abs_az",
    "multipath_proxy",
    "clutter_proxy",
    "n_detections",
)


def implementation_hash():
    """Record generator implementation so a resumed run cannot mix edited simulators."""
    from pathlib import Path

    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in (
        "config.py",
        "scene_torch.py",
        "radar_torch.py",
        "tensor_utils.py",
        "dataset_torch.py",
        "generate_torch.py",
    ):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
