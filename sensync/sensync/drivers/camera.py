"""Pinhole-type sensors that yield a target pixel track: RGB, thermal (IR), event camera.

Phase-1 note: the event driver ingests a *target centroid track* (e.g. from a
detector run on binned events). Raw event packets (x, y, t, polarity) are a later phase.
"""
from __future__ import annotations

import numpy as np

from ..registry import DRIVERS
from ..schema import EventStream, FrameStream, Intrinsics, Pose, SensorType, TrackStream
from .base import SensorDriver

_ASSUMED_RES = (640, 480)


class PinholeTrackDriver(SensorDriver):
    sensor_type = SensorType.RGB
    default_columns = {"t": "t_ns", "u": "u", "v": "v"}

    def ingest(self, table, cfg):
        kind = cfg.get("kind", "track")
        if kind == "track":
            return self._ingest_track(table, cfg)
        if kind == "events":
            return self._ingest_events(table, cfg)
        if kind == "frames":
            return self._ingest_frames(table, cfg)
        raise ValueError(f"stream '{cfg['id']}': unknown kind '{kind}' (track | events | frames)")

    def _calibration(self, cfg, warnings):
        intr = cfg.get("intrinsics")
        intr = Intrinsics.from_dict(intr) if isinstance(intr, dict) else None
        known = intr is not None
        if intr is None:
            w, h = cfg.get("resolution", _ASSUMED_RES)
            warnings.append(
                "intrinsics unknown; assumed fx=fy=width, principal point at image centre"
                + ("" if "resolution" in cfg else f" (resolution also unknown, assumed {w}x{h})"))
            intr = Intrinsics(fx=float(w), fy=float(w), cx=w / 2.0, cy=h / 2.0, width=int(w), height=int(h))
        pose = cfg.get("pose")
        pose = Pose.from_dict(pose) if isinstance(pose, dict) else None
        return intr, pose, known

    def _ingest_track(self, table, cfg):
        warnings: list[str] = []
        cols = {**self.default_columns, **cfg.get("columns", {})}
        traw, tfin = self._time_column(table, cols)
        u = np.asarray(table[cols["u"]], dtype=float)
        v = np.asarray(table[cols["v"]], dtype=float)
        has_wh = "w" in cols and "h" in cols
        arrays = {"uv": np.stack([u, v], axis=1)}
        ok = tfin & np.isfinite(u) & np.isfinite(v)
        if has_wh:
            arrays["wh"] = np.stack([np.asarray(table[cols["w"]], dtype=float),
                                     np.asarray(table[cols["h"]], dtype=float)], axis=1)
            ok &= np.isfinite(arrays["wh"]).all(axis=1)
        if not ok.all():
            warnings.append(f"{int((~ok).sum())} rows with missing/non-finite time or pixel data dropped")
        try:
            t_ns, arrs = self._sort_and_clean(self._to_ns(traw[ok], cfg), {k: a[ok] for k, a in arrays.items()},
                                              warnings)
        except ValueError as e:
            raise ValueError(f"stream '{cfg['id']}': {e}") from None
        intr, pose, known = self._calibration(cfg, warnings)
        return TrackStream(
            id=cfg["id"], sensor_type=self.sensor_type, driver=self.name, t_ns=t_ns, data=arrs,
            intrinsics=intr, pose=pose,
            meta={"warnings": warnings, "intrinsics_known": known, "extrinsics_known": pose is not None},
        )

    def _ingest_events(self, table, cfg):
        if self.sensor_type != SensorType.EVENT:
            raise ValueError(f"stream '{cfg['id']}': kind 'events' needs an event camera driver")
        warnings: list[str] = []
        cols = {"t": "t", "x": "x", "y": "y", "p": "p", **cfg.get("columns", {})}
        traw, tfin = self._time_column(table, cols)
        t_ns = self._to_ns(traw[tfin], cfg)
        x, y = np.asarray(table[cols["x"]])[tfin], np.asarray(table[cols["y"]])[tfin]
        p = np.asarray(table[cols["p"]])[tfin] if cols["p"] in table else None
        if not tfin.all():
            warnings.append(f"{int((~tfin).sum())} events with missing time dropped")
        if len(t_ns) == 0:
            raise ValueError(f"stream '{cfg['id']}': no valid events")
        if np.any(np.diff(t_ns) < 0):
            order = np.argsort(t_ns, kind="stable")
            t_ns, x, y = t_ns[order], x[order], y[order]
            p = None if p is None else p[order]
            warnings.append("event timestamps were not sorted; sorted them")
        intr, pose, known = self._calibration(cfg, warnings)
        return EventStream(id=cfg["id"], sensor_type=self.sensor_type, driver=self.name, t_ns=t_ns,
                           x=x.astype(np.int16), y=y.astype(np.int16), p=p, intrinsics=intr, pose=pose,
                           meta={"warnings": warnings, "intrinsics_known": known, "extrinsics_known": pose is not None})

    def _ingest_frames(self, table, cfg):
        from pathlib import Path

        warnings: list[str] = []
        cols = {"t": "t", "path": "path", **cfg.get("columns", {})}
        traw, tfin = self._time_column(table, cols)
        paths = [str(q) for q in np.asarray(table[cols["path"]])]
        base = Path(cfg.get("_base_dir", "."))
        paths = [str(base / q) if not Path(q).is_absolute() else q for q in paths]
        keep = np.where(tfin)[0]
        if len(keep) != len(paths):
            warnings.append(f"{len(paths) - len(keep)} frames with missing time dropped")
        if len(keep) == 0:
            raise ValueError(f"stream '{cfg['id']}': no valid frames")
        t_ns = self._to_ns(traw[keep], cfg)
        order = np.argsort(t_ns, kind="stable")
        intr, pose, known = self._calibration(cfg, warnings)
        return FrameStream(id=cfg["id"], sensor_type=self.sensor_type, driver=self.name, t_ns=t_ns[order],
                           paths=[paths[keep[i]] for i in order], intrinsics=intr, pose=pose,
                           meta={"warnings": warnings, "intrinsics_known": known, "extrinsics_known": pose is not None})

    def los(self, stream):
        return stream.intrinsics.ray(stream.data["uv"])

    def measure(self, spec, pos_world, rng):
        pc = spec.pose.apply(pos_world)
        uv, z = spec.intrinsics.project(pc)
        w, h = spec.intrinsics.width, spec.intrinsics.height
        with np.errstate(invalid="ignore"):
            inside = (z > 1.0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        keep = inside & (rng.random(len(uv)) >= spec.miss_prob)
        uv = uv + rng.normal(0.0, spec.noise["px"], uv.shape)
        cols = {"u": uv[keep, 0], "v": uv[keep, 1]}
        if getattr(spec, "box_m", None) is not None:  # apparent target size in pixels (pinhole), small noise
            wm, hm = spec.box_m
            sz = rng.normal(0.0, spec.noise.get("wh_px", 0.3), (len(uv), 2))
            cols["w"] = (spec.intrinsics.fx * wm / z + sz[:, 0])[keep]
            cols["h"] = (spec.intrinsics.fy * hm / z + sz[:, 1])[keep]
        return keep, cols


@DRIVERS.register("rgb_camera")
class RGBCameraDriver(PinholeTrackDriver):
    sensor_type = SensorType.RGB


@DRIVERS.register("thermal_camera")
class ThermalCameraDriver(PinholeTrackDriver):
    sensor_type = SensorType.THERMAL


@DRIVERS.register("event_camera")
class EventCameraDriver(PinholeTrackDriver):
    sensor_type = SensorType.EVENT
