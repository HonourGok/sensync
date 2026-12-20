"""Radar driver (point/target detections). Frame: x right, y down, z forward."""
from __future__ import annotations

import numpy as np

from ..registry import DRIVERS
from ..schema import Pose, SensorType, TrackStream
from .base import SensorDriver


@DRIVERS.register("radar_4d")
class Radar4DDriver(SensorDriver):
    sensor_type = SensorType.RADAR
    default_columns = {"t": "t_ns", "x": "x", "y": "y", "z": "z"}

    def ingest(self, table, cfg):
        if cfg.get("kind", "track") != "track":
            raise ValueError(f"stream '{cfg['id']}': radar_4d only supports kind 'track' for now")
        warnings: list[str] = []
        cols = {**self.default_columns, **cfg.get("columns", {})}
        traw, tfin = self._time_column(table, cols)
        xyz = np.stack([np.asarray(table[cols[k]], dtype=float) for k in "xyz"], axis=1)
        ok = tfin & np.isfinite(xyz).all(axis=1)
        if not ok.all():
            warnings.append(f"{int((~ok).sum())} rows with missing/non-finite time or coordinates dropped")
        try:
            t_ns, arrs = self._sort_and_clean(self._to_ns(traw[ok], cfg), {"xyz": xyz[ok]}, warnings)
        except ValueError as e:
            raise ValueError(f"stream '{cfg['id']}': {e}") from None
        pose = cfg.get("pose")
        pose = Pose.from_dict(pose) if isinstance(pose, dict) else None
        return TrackStream(
            id=cfg["id"], sensor_type=self.sensor_type, driver=self.name, t_ns=t_ns, data=arrs,
            pose=pose, meta={"warnings": warnings, "extrinsics_known": pose is not None},
        )

    def los(self, stream):
        xyz = stream.data["xyz"]
        n = np.linalg.norm(xyz, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return xyz / n

    def measure(self, spec, pos_world, rng):
        p = spec.pose.apply(pos_world)
        r = np.linalg.norm(p, axis=1)
        az = np.arctan2(p[:, 0], p[:, 2])
        el = np.arctan2(-p[:, 1], np.hypot(p[:, 0], p[:, 2]))
        inside = (p[:, 2] > 1) & (np.abs(az) < np.deg2rad(60)) & (np.abs(el) < np.deg2rad(30)) & (r > 20) & (r < 400)
        keep = inside & (rng.random(len(r)) >= spec.miss_prob)
        sa = np.deg2rad(spec.noise["ang_deg"])
        r = r + rng.normal(0.0, spec.noise["range"], r.shape)
        az = az + rng.normal(0.0, sa, az.shape)
        el = el + rng.normal(0.0, sa, el.shape)
        x = r * np.cos(el) * np.sin(az)
        z = r * np.cos(el) * np.cos(az)
        y = -r * np.sin(el)
        return keep, {"x": x[keep], "y": y[keep], "z": z[keep]}


@DRIVERS.register("position_3d")
class Position3DDriver(SensorDriver):
    """Metric 3D positions in some world frame (laser tracker, motion capture, GNSS-local...). No line of sight: it has no
    sensor origin. Usable for time alignment against another metric stream (TimeAlignStage(signal='linear'): the 3D speed
    does not depend on the frame), not for spatial_align (needs a sensor-centred direction)."""
    sensor_type = SensorType.RADAR  # closest existing type; the type enum is closed (known limitation)
    default_columns = {"t": "t_ns", "x": "x", "y": "y", "z": "z"}

    def ingest(self, table, cfg):
        if cfg.get("kind", "track") != "track":
            raise ValueError(f"stream '{cfg['id']}': position_3d only supports kind 'track'")
        warnings: list[str] = []
        cols = {**self.default_columns, **cfg.get("columns", {})}
        traw, tfin = self._time_column(table, cols)
        xyz = np.stack([np.asarray(table[cols[k]], dtype=float) for k in "xyz"], axis=1)
        ok = tfin & np.isfinite(xyz).all(axis=1)
        if not ok.all():
            warnings.append(f"{int((~ok).sum())} rows with missing/non-finite time or coordinates dropped")
        try:
            t_ns, arrs = self._sort_and_clean(self._to_ns(traw[ok], cfg), {"xyz": xyz[ok]}, warnings)
        except ValueError as e:
            raise ValueError(f"stream '{cfg['id']}': {e}") from None
        return TrackStream(id=cfg["id"], sensor_type=self.sensor_type, driver=self.name, t_ns=t_ns, data=arrs,
                           meta={"warnings": warnings, "extrinsics_known": False})

    def los(self, stream):
        raise ValueError("position_3d streams have no line of sight (no sensor origin); use TimeAlignStage(signal='linear')")
