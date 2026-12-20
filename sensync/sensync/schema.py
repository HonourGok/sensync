"""Canonical data model.

Conventions (the "standard"):
  * time: int64 nanoseconds on the *sensor's own clock*; aligned copy in Stream.t_aligned_ns
  * world / sensor frames: right-handed, x right, y down, z forward (camera convention)
  * Pose maps world -> sensor:  x_sensor = R @ x_world + t
  * every Label carries its provenance (source) and a confidence in [0, 1]

Phase-1 scope: streams are *target-level* measurements (pixel centroid track for
cameras, 3D point for radar). Raw frames / raw event packets are a later phase.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Optional

import numpy as np


class SensorType(str, Enum):
    RGB = "rgb"
    THERMAL = "thermal"
    EVENT = "event"
    RADAR = "radar"
    REFERENCE = "reference"


@dataclass
class TimeModel:
    """sensor_time = (1 + drift) * true_time + offset.

    Latency and offset are not separable from timestamps alone, so latency is
    folded into offset_s.
    """

    offset_s: float = 0.0
    drift: float = 0.0  # dimensionless, s/s (1e-6 == 1 ppm)

    def to_sensor(self, t_true_s):
        return (1.0 + self.drift) * np.asarray(t_true_s, dtype=float) + self.offset_s

    def to_true(self, t_sensor_s):
        return (np.asarray(t_sensor_s, dtype=float) - self.offset_s) / (1.0 + self.drift)


@dataclass
class Pose:
    """sensor_from_world rigid transform."""

    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply(self, pts_world):
        return np.atleast_2d(pts_world) @ self.R.T + self.t

    @staticmethod
    def from_euler_deg(roll=0.0, yaw=0.0, pitch=0.0, t=(0.0, 0.0, 0.0)) -> "Pose":
        from scipy.spatial.transform import Rotation

        R = Rotation.from_euler("zyx", [roll, yaw, pitch], degrees=True).as_matrix()
        return Pose(R=R, t=np.asarray(t, dtype=float))

    def to_dict(self):
        return {"R": np.asarray(self.R).tolist(), "t": np.asarray(self.t).tolist()}

    @staticmethod
    def from_dict(d) -> "Pose":
        return Pose(R=np.asarray(d["R"], dtype=float), t=np.asarray(d["t"], dtype=float))


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def project(self, pts_cam):
        """pts_cam (N,3) -> uv (N,2), z (N,). Points with z<=0 get NaN uv."""
        p = np.atleast_2d(pts_cam)
        z = p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * p[:, 0] / z + self.cx
            v = self.fy * p[:, 1] / z + self.cy
        uv = np.stack([u, v], axis=1)
        uv[z <= 0] = np.nan
        return uv, z

    def ray(self, uv):
        """pixel (N,2) -> unit line-of-sight vectors (N,3) in the camera frame."""
        uv = np.atleast_2d(uv)
        d = np.stack([(uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy, np.ones(len(uv))], axis=1)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def to_dict(self):
        return {k: (int(v) if k in ("width", "height") else float(v)) for k, v in self.__dict__.items()}

    @staticmethod
    def from_dict(d) -> "Intrinsics":
        return Intrinsics(
            fx=float(d["fx"]), fy=float(d["fy"]), cx=float(d["cx"]), cy=float(d["cy"]),
            width=int(d["width"]), height=int(d["height"]),
        )


@dataclass
class ClockModel:
    """How to map a stream's recorded clock onto the reference clock: aligned = recorded - offset_s - drift * (recorded - t_ref).

    status: 'unknown' (nothing applied) | 'reference' | 'given' (from the manifest) | 'ok' (estimated,
    passed the gate) | 'weak' (estimated but unreliable -> NOT applied).
    """

    offset_s: float = 0.0
    status: str = "unknown"
    drift: float = 0.0  # s/s (1e-6 = 1 ppm): the offset grows by drift per second of recorded time
    t_ref_ns: int = 0  # recorded-clock time at which offset_s holds (only matters when drift != 0)

    @property
    def applied(self) -> bool:
        return self.status in ("reference", "given", "ok")

    @property
    def offset_ns(self) -> int:
        return int(round(self.offset_s * 1e9)) if self.applied else 0

    def align_ns(self, t_ns: np.ndarray) -> np.ndarray:
        """recorded -> reference clock: t - offset - drift * (t - t_ref). Exact integer path when there is no drift."""
        t_ns = np.asarray(t_ns)
        if not self.applied or self.drift == 0.0:
            return t_ns - self.offset_ns
        return (t_ns - self.offset_ns - np.rint(self.drift * (t_ns - self.t_ref_ns).astype(float)).astype(np.int64)).astype(np.int64)


@dataclass(kw_only=True)
class StreamBase:
    """Common part of every stream. Subclasses add the payload; the payload kind decides what a stage can do."""

    kind: ClassVar[str] = "base"
    id: str
    sensor_type: SensorType
    driver: str
    t_ns: np.ndarray  # int64, sorted (ties allowed), sensor clock. May be a memmap.
    intrinsics: Optional[Intrinsics] = None
    pose: Optional[Pose] = None  # sensor_from_reference rotation (translation ignored for distant targets)
    clock: ClockModel = field(default_factory=ClockModel)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(len(self.t_ns))

    @property
    def t_aligned_ns(self) -> np.ndarray:
        """Timestamps on the reference clock (computed on demand from `clock`; a copy)."""
        return self.clock.align_ns(self.t_ns)


@dataclass(kw_only=True)
class TrackStream(StreamBase):
    """Target-level measurements: cameras -> data['uv'] (N,2) pixels (+ optional data['wh']); radar -> data['xyz']."""

    kind: ClassVar[str] = "track"
    data: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(kw_only=True)
class FrameStream(StreamBase):
    """Images on disk, one file per timestamp. Nothing is loaded until read(i)."""

    kind: ClassVar[str] = "frames"
    paths: list[str] = field(default_factory=list)

    def read(self, i: int) -> np.ndarray:
        path = self.paths[i]
        if str(path).endswith(".npy"):
            return np.load(path)
        from PIL import Image  # lazy: only needed when pixels are actually requested

        with Image.open(path) as im:
            return np.asarray(im)


@dataclass(kw_only=True)
class EventStream(StreamBase):
    """Raw events (x, y, polarity) with sorted timestamps; slice() returns views, never copies."""

    kind: ClassVar[str] = "events"
    x: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int16))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int16))
    p: Optional[np.ndarray] = None

    def slice(self, t0_ns: int, t1_ns: int):
        """Events with t0_ns <= t < t1_ns on the *recorded* clock, as views: (t_ns, x, y, p)."""
        i0, i1 = np.searchsorted(self.t_ns, [t0_ns, t1_ns], side="left")
        return self.t_ns[i0:i1], self.x[i0:i1], self.y[i0:i1], None if self.p is None else self.p[i0:i1]


Stream = TrackStream  # backwards-compatible name


@dataclass
class Box2DLabels:
    """2D box labels for one stream. xywh = (centre x, centre y, width, height) in pixels.

    source: 'gt' | 'interpolated' | 'transferred'; confidence in [0, 1]. Times are on the stream's recorded clock.
    """

    stream_id: str
    t_ns: np.ndarray
    track_id: np.ndarray
    xywh: np.ndarray
    source: np.ndarray
    confidence: np.ndarray

    def __len__(self):
        return int(len(self.t_ns))

    @staticmethod
    def empty(stream_id: str) -> "Box2DLabels":
        return Box2DLabels(stream_id, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 4)),
                           np.zeros(0, dtype="U12"), np.zeros(0))

    def select(self, mask) -> "Box2DLabels":
        return Box2DLabels(self.stream_id, self.t_ns[mask], self.track_id[mask], self.xywh[mask],
                           self.source[mask], self.confidence[mask])

    @staticmethod
    def merge(parts, priority=("gt", "tracked", "consensus", "transferred", "interpolated", "disputed")) -> "Box2DLabels":
        """concat, then ONE box per (time, track): lowest source rank wins, then highest confidence."""
        cat = Box2DLabels.concat(parts)
        rank = np.array([priority.index(x) if x in priority else len(priority) for x in cat.source])
        o = np.lexsort((-cat.confidence, rank, cat.track_id, cat.t_ns))
        cat = cat.select(o)
        first = np.concatenate([[True], (np.diff(cat.t_ns) != 0) | (np.diff(cat.track_id) != 0)])
        return cat.select(first)

    @staticmethod
    def concat(parts) -> "Box2DLabels":
        parts = [q for q in parts if len(q)]
        if not parts:
            raise ValueError("nothing to concatenate")
        o = np.argsort(np.concatenate([q.t_ns for q in parts]), kind="stable")
        cat = lambda f: np.concatenate([getattr(q, f) for q in parts])[o]  # noqa: E731
        return Box2DLabels(parts[0].stream_id, cat("t_ns"), cat("track_id"), cat("xywh"), cat("source"),
                           cat("confidence"))


@dataclass
class Recording:
    id: str
    streams: dict[str, StreamBase]
    reference: Optional[str] = None
    labels: dict[str, Box2DLabels] = field(default_factory=dict)
    timeline: Optional[dict] = None  # filled by the resample stage
    fused: Optional[Any] = None  # FusedTrack, filled by fuse_tracks
    mot: Optional[Any] = None  # MotResult, filled by associate_tracks
    warnings: list[str] = field(default_factory=list)
    report: list[dict] = field(default_factory=list)

    @property
    def t0_ns(self) -> int:
        return int(min(s.t_ns[0] for s in self.streams.values() if s.n))
