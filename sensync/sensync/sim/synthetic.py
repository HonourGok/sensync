"""Synthetic multi-sensor recordings with *known* time offsets / drift.

Measurement-level simulation only: a 3D target trajectory is observed by each
sensor through the same drivers used for real data (pixel centroids for the
cameras, noisy range/azimuth/elevation for radar). No image or event-physics
rendering. Results on this data therefore say how well *alignment* works given
the stated noise levels, not how well detection works on real imagery.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import CubicSpline

from .. import drivers  # noqa: F401
from ..registry import DRIVERS
from ..schema import Intrinsics, Pose, Recording, SensorType, TimeModel

T_START = 10.0  # true time (s) of the first possible sample, keeps sensor times positive


@dataclass
class SensorSpec:
    id: str
    driver: str
    rate_hz: float
    pose: Pose
    noise: dict
    miss_prob: float
    jitter_s: float
    time_model: TimeModel
    intrinsics: Intrinsics | None = None
    box_m: tuple | None = None  # target size in metres (width, height); cameras then also emit pixel w/h


@dataclass
class SimResult:
    tables: dict
    cfgs: dict
    specs: dict
    traj: object
    duration_s: float
    reference: str = "ev1"

    def true_box(self, sensor_id: str, t_recorded_s) -> np.ndarray:
        """Noise-free (cx, cy, w, h) of the target in `sensor_id` at recorded times (seconds, sensor clock)."""
        spec = self.specs[sensor_id]
        t_rel = spec.time_model.to_true(np.atleast_1d(t_recorded_s)) - T_START
        pc = spec.pose.apply(self.traj(t_rel))
        uv, z = spec.intrinsics.project(pc)
        wm, hm = spec.box_m
        return np.column_stack([uv, spec.intrinsics.fx * wm / z, spec.intrinsics.fy * hm / z])

    def true_rotation(self, sensor_id: str):
        """Rotation from the reference sensor frame into `sensor_id`'s frame (translation ignored)."""
        return self.specs[sensor_id].pose.R @ self.specs[self.reference].pose.R.T

    def true_delay_s(self, sensor_id: str, t_ref_recorded_s: float) -> float:
        """True (recorded_B - recorded_A) at reference-recorded time t (seconds, absolute sensor clock)."""
        A = self.specs[self.reference].time_model
        B = self.specs[sensor_id].time_model
        t_true = A.to_true(t_ref_recorded_s)
        return float(B.to_sensor(t_true) - t_ref_recorded_s)


def make_trajectory(duration_s, seed=0, center=(0.0, 0.0, 180.0), accel_sigma=8.0, accel_tau=0.8,
                    vel_tau=4.0, spring=0.10, axis_scale=(1.0, 0.35, 0.6)):
    """Smooth random manoeuvring trajectory: OU acceleration -> damped velocity -> position with a spring to centre."""
    rng = np.random.default_rng(seed)
    dt = 0.002
    n = int(duration_s / dt) + 2
    c = np.asarray(center, dtype=float)
    sc = np.asarray(axis_scale, dtype=float)
    a = np.zeros(3)
    v = np.zeros(3)
    p = c.copy()
    P = np.empty((n, 3))
    for i in range(n):
        a += -a / accel_tau * dt + accel_sigma * np.sqrt(2.0 / accel_tau * dt) * rng.normal(size=3) * sc
        v += (a - v / vel_tau - spring * (p - c)) * dt
        p = p + v * dt
        P[i] = p
    t = np.arange(n) * dt
    cs = CubicSpline(t, P)
    return lambda tt: cs(np.clip(tt, 0.0, t[-1]))


def default_suite(offsets_ms=None, drifts_ppm=None):
    offsets_ms = {"ev1": 0.0, "rgb1": 37.0, "ir1": -24.0, "rad1": 85.0, **(offsets_ms or {})}
    drifts_ppm = {"ev1": 0.0, "rgb1": 0.0, "ir1": 0.0, "rad1": 0.0, **(drifts_ppm or {})}

    def tm(i):
        return TimeModel(offset_s=offsets_ms[i] * 1e-3, drift=drifts_ppm[i] * 1e-6)

    return {
        "ev1": SensorSpec("ev1", "event_camera", 1000.0, Pose.from_euler_deg(yaw=1.0, t=(0.1, 0.0, 0.0)),
                          {"px": 1.0}, 0.01, 0.0, tm("ev1"), Intrinsics(260, 260, 173, 130, 346, 260),
                          box_m=(1.0, 0.4)),
        "rgb1": SensorSpec("rgb1", "rgb_camera", 30.0, Pose.from_euler_deg(yaw=-0.8, pitch=0.5, t=(-0.2, 0.05, 0.0)),
                           {"px": 0.6}, 0.03, 3e-4, tm("rgb1"), Intrinsics(520, 520, 320, 180, 640, 360),
                           box_m=(1.0, 0.4)),
        "ir1": SensorSpec("ir1", "thermal_camera", 30.0, Pose.from_euler_deg(roll=1.5, t=(0.0, -0.15, 0.05)),
                          {"px": 0.8}, 0.02, 3e-4, tm("ir1"), Intrinsics(900, 900, 320, 256, 640, 512),
                          box_m=(1.0, 0.4)),
        "rad1": SensorSpec("rad1", "radar_4d", 15.0, Pose.from_euler_deg(yaw=2.0, pitch=-1.0, t=(0.3, 0.4, 0.0)),
                           {"range": 0.5, "ang_deg": 0.5}, 0.10, 2e-3, tm("rad1")),
    }


def simulate(duration_s=30.0, seed=0, offsets_ms=None, drifts_ppm=None, traj=None, specs=None) -> SimResult:
    rng = np.random.default_rng(seed + 1000)
    traj = traj or make_trajectory(duration_s, seed=seed)
    specs = specs or default_suite(offsets_ms, drifts_ppm)
    tables, cfgs = {}, {}
    for sid, spec in specs.items():
        drv = DRIVERS[spec.driver]()
        step = 1.0 / spec.rate_hz
        t_rel = np.arange(rng.uniform(0, step), duration_s, step)
        keep, cols = drv.measure(spec, traj(t_rel), rng)
        t_true = T_START + t_rel[keep]
        t_sens = spec.time_model.to_sensor(t_true) + rng.normal(0.0, spec.jitter_s, t_true.shape)
        table = {"t_ns": np.round(t_sens * 1e9).astype(np.int64), **cols}
        tables[sid] = table
        cfg = {"id": sid, "driver": spec.driver, "reader": "npz", "path": f"{sid}.npz", "time_unit": "ns",
               "pose": "unknown"}
        if spec.intrinsics is not None:
            cfg["intrinsics"] = spec.intrinsics.to_dict()
        if "w" in cols:
            cfg["columns"] = {"t": "t_ns", "u": "u", "v": "v", "w": "w", "h": "h"}
        cfgs[sid] = cfg
    return SimResult(tables=tables, cfgs=cfgs, specs=specs, traj=traj, duration_s=duration_s)


def build_recording(sim: SimResult, reference: str | None = None) -> Recording:
    streams, warnings = {}, []
    for sid, table in sim.tables.items():
        stream = DRIVERS[sim.cfgs[sid]["driver"]]().ingest(table, sim.cfgs[sid])
        warnings += [f"[{sid}] {w}" for w in stream.meta.get("warnings", [])]
        streams[sid] = stream
    return Recording(id="synthetic", streams=streams, reference=reference or sim.reference, warnings=warnings)


def write_dataset(sim: SimResult, outdir) -> Path:
    """Write the simulation as npz files + a manifest.yaml (exercises the real reader/manifest path)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for sid, table in sim.tables.items():
        np.savez(outdir / f"{sid}.npz", **table)
    manifest = {"recording": "synthetic", "reference": sim.reference, "streams": list(sim.cfgs.values())}
    p = outdir / "manifest.yaml"
    p.write_text(yaml.safe_dump(manifest, sort_keys=False))
    return p
