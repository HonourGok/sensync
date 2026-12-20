"""fuse_tracks: ONE track of the target in the common plane, from every sensor that currently sees it.

Every track stream (camera pixels, radar angles) is turned into a unit line-of-sight vector in the REFERENCE frame
(needs time alignment + rotation pose first), expressed as two angles (mrad) in a tangent plane around the mean
direction, and smoothed together with the same Kalman/RTS smoother used by track_fill. Handoff is therefore not a
special case: when the target leaves one sensor's field of view the others keep the track alive, and when it comes
back the fused track predicts where it will appear (`FusedTrack.pixels_in`), with the posterior std.

Single target only. With several targets this needs data association (not implemented): the fused track would be a
mixture. What this does NOT do: tell two similar targets apart after a long loss. Identity here means "the one track".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..registry import DRIVERS, STAGES
from ..schema import Recording, TrackStream
from .kalman import smooth_track


@dataclass
class FusedTrack:
    t_ns: np.ndarray          # aligned time of each node
    los: np.ndarray           # (N,3) unit vector in the reference frame
    std_mrad: np.ndarray      # (N,) 1-sigma angular uncertainty
    seen_by: dict = field(default_factory=dict)  # stream id -> bool (N): a real measurement is near this node
    used: list = field(default_factory=list)

    def pixels_in(self, rec: Recording, stream_id: str):
        """Where the fused track falls in a camera: (uv (N,2), std_px (N,), in_fov (N,))."""
        S = rec.streams[stream_id]
        d = (S.pose.R @ self.los.T).T
        uv, z = S.intrinsics.project(d)
        K = S.intrinsics
        with np.errstate(invalid="ignore"):
            inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < K.width) & (uv[:, 1] >= 0) & (uv[:, 1] < K.height)
        return uv, self.std_mrad * 1e-3 * 0.5 * (K.fx + K.fy), inside


def _basis(c):
    a = np.array([0.0, 1.0, 0.0]) if abs(c[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, c); e1 /= np.linalg.norm(e1)
    return e1, np.cross(c, e1)


@STAGES.register("fuse_tracks")
class FuseTracksStage:
    """Parameters: streams (default all usable), sigma_px {id: px} (default_sigma_px for the rest), sigma_deg (streams
    without pixels, e.g. radar), floor_mrad (alignment error added in quadrature), rate_hz (fused node rate),
    seen_gap_periods (a stream 'sees' a node if one of its samples is within this many of its own periods)."""

    def __init__(self, streams=None, sigma_px=None, default_sigma_px=1.0, sigma_deg=0.5, floor_mrad=0.3,
                 rate_hz=100.0, seen_gap_periods=3.0):
        self.streams, self.sigma_px = streams, sigma_px or {}
        self.default_sigma_px, self.sigma_deg, self.floor_mrad = default_sigma_px, sigma_deg, floor_mrad
        self.rate_hz, self.seen_gap_periods = rate_hz, seen_gap_periods

    def run(self, rec: Recording) -> Recording:
        parts, used = [], []
        for sid, S in rec.streams.items():
            if self.streams is not None and sid not in self.streams:
                continue
            if not isinstance(S, TrackStream) or S.pose is None or not S.clock.applied:
                if self.streams is not None:
                    rec.warnings.append(f"fuse_tracks: '{sid}' needs a track, a pose and an applied clock; skipped")
                continue
            d = DRIVERS[S.driver]().los(S)
            ok = np.isfinite(d).all(axis=1)
            d_ref = (S.pose.R.T @ d[ok].T).T
            if S.intrinsics is not None:
                sg = self.sigma_px.get(sid, self.default_sigma_px) / (0.5 * (S.intrinsics.fx + S.intrinsics.fy)) * 1e3
            else:
                sg = np.deg2rad(self.sigma_deg) * 1e3
            # rotation uncertainty of that stream (split-half angle from spatial_align) is a floor on its accuracy
            est = S.meta.get("spatial_estimate") or {}
            floor = max(self.floor_mrad, np.deg2rad(est.get("split_half_deg") or 0.0) * 1e3)
            parts.append((sid, S.t_aligned_ns[ok] / 1e9, d_ref, np.hypot(sg, floor), S))
            used.append(sid)
        if not parts:
            rec.warnings.append("fuse_tracks: no usable stream")
            return rec
        c = np.concatenate([p[2] for p in parts]).mean(axis=0); c /= np.linalg.norm(c)
        e1, e2 = _basis(c)
        t = np.concatenate([p[1] for p in parts]); d = np.concatenate([p[2] for p in parts])
        sg = np.concatenate([np.full(len(p[1]), p[3]) for p in parts])
        den = d @ c
        z = np.column_stack([d @ e1 / den, d @ e2 / den]) * 1e3  # mrad in the tangent plane
        o = np.argsort(t, kind="stable")
        grid = np.arange(t.min(), t.max(), 1.0 / self.rate_hz)
        r = smooth_track(t[o], z[o], sg[o], grid)
        v = (r["mean"] * 1e-3)
        los = c[None] + v[:, :1] * e1[None] + v[:, 1:] * e2[None]
        los /= np.linalg.norm(los, axis=1, keepdims=True)
        seen = {}
        for sid, ts, _, _, S in parts:
            per = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
            j = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
            seen[sid] = np.minimum(np.abs(ts[j] - grid), np.abs(ts[j - 1] - grid)) <= self.seen_gap_periods * per
        rec.fused = FusedTrack(np.round(grid * 1e9).astype(np.int64), los, r["std"], seen, used)
        rec.report.append({"stage": "fuse_tracks", "streams": used, "nodes": int(len(grid)),
                           "median_std_mrad": float(np.median(r["std"]))})
        return rec
