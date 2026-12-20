"""Rotation-only spatial alignment from the target's own line of sight (Kabsch / Wahba), and 2D box transfer.

Assumes a distant target: translation between sensors (parallax) is ignored. Needs time alignment first
(streams whose clock is not applied are skipped, because a time error becomes a rotation error).
`pose` of every aligned stream = rotation from the REFERENCE sensor frame into that sensor's frame.
"""
from __future__ import annotations

import numpy as np

from .labels import interp_boxes
from .registry import DRIVERS, STAGES
from .schema import Box2DLabels, Pose, Recording, TrackStream


def los_at(stream: TrackStream, t_query_aligned_ns, max_gap_s=0.2):
    """Unit LOS vectors of a track stream interpolated at aligned query times. Returns (dirs (Q,3), valid (Q,))."""
    d = DRIVERS[stream.driver]().los(stream)
    t = stream.t_aligned_ns
    ok = np.isfinite(d).all(axis=1)
    t, d = t[ok], d[ok]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, d = t[keep], d[keep]
    q = np.asarray(t_query_aligned_ns)
    ts, qs = (t - t[0]) / 1e9, (q - t[0]) / 1e9
    out = np.column_stack([np.interp(qs, ts, d[:, k]) for k in range(3)])
    j = np.clip(np.searchsorted(ts, qs), 1, len(ts) - 1)
    valid = (qs >= ts[0]) & (qs <= ts[-1]) & ((ts[j] - ts[j - 1]) <= max_gap_s)
    n = np.linalg.norm(out, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = out / n
    return out, valid & np.isfinite(out).all(axis=1)


def kabsch(a, b):
    """R minimising sum |b - R a|^2 for unit vectors a, b (N,3)."""
    U, _, Vt = np.linalg.svd(a.T @ b)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0)))


def rotation_error_deg(R1, R2):
    return float(np.degrees(np.arccos(np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1.0, 1.0))))


def fit_rotation(A, B, trim_mads=3.0):
    """Trimmed Kabsch fit. Returns (R, keep_mask)."""
    keep = np.ones(len(A), bool)
    for _ in range(3):  # drop gross outliers (false alarms, gaps)
        R = kabsch(A[keep], B[keep])
        err = angle_deg(B, (R @ A.T).T)
        med = np.median(err[keep])
        mad = 1.4826 * np.median(np.abs(err[keep] - med))
        keep = err <= med + trim_mads * max(mad, 1e-3)
    return kabsch(A[keep], B[keep]), keep


@STAGES.register("spatial_align")
class SpatialAlignStage:
    def __init__(self, reference=None, max_gap_s=0.2, min_points=200, max_rms_deg=3.0, max_split_half_deg=0.5,
                 min_los_spread_deg=1.0, trim_mads=3.0):
        self.reference = reference
        self.max_gap_s = max_gap_s
        self.min_points = min_points
        self.max_rms_deg = max_rms_deg  # sanity bound only: a noisy sensor (radar) legitimately has a large residual
        self.max_split_half_deg = max_split_half_deg  # consistency of the rotation fitted on the two time halves
        # Measured (bench/spatial_transfer.py, sim): LOS spread 10 deg -> 0.1 deg rotation error; 2.7 -> 0.1-0.3;
        # 1 -> 0.2-0.8; 0.4 -> 0.4-2.9. Below ~1 deg the rotation about the boresight is not observable.
        self.min_los_spread_deg = min_los_spread_deg
        self.trim_mads = trim_mads

    def run(self, rec: Recording) -> Recording:
        ref = self.reference or rec.reference
        if ref is None or not isinstance(rec.streams.get(ref), TrackStream):
            rec.warnings.append("spatial_align: needs a reference stream with a target track")
            return rec
        rs = rec.streams[ref]
        rs.pose = rs.pose or Pose()
        for sid, s in rec.streams.items():
            if sid == ref or not isinstance(s, TrackStream):
                continue
            if s.pose is not None:
                continue  # extrinsics given in the manifest are never overwritten
            if not s.clock.applied:
                rec.warnings.append(f"spatial_align: '{sid}' has no reliable time alignment; skipped")
                continue
            A, valid = los_at(rs, s.t_aligned_ns, self.max_gap_s)
            B = DRIVERS[s.driver]().los(s)
            valid &= np.isfinite(B).all(axis=1)
            A, B = A[valid], B[valid]
            if len(A) < self.min_points:
                rec.warnings.append(f"spatial_align: '{sid}' only {len(A)} usable pairs (< {self.min_points})")
                continue
            R, keep = fit_rotation(A, B, self.trim_mads)
            rms = float(np.sqrt(np.mean(angle_deg(B[keep], (R @ A[keep].T).T) ** 2)))
            half = len(A) // 2
            R1, _ = fit_rotation(A[:half], B[:half], self.trim_mads)
            R2, _ = fit_rotation(A[half:], B[half:], self.trim_mads)
            split = rotation_error_deg(R1, R2)
            # spread of the LOS directions bounds what is observable (rotation about the mean LOS is weak)
            mean_dir = A[keep].mean(0)
            mean_dir /= np.linalg.norm(mean_dir)
            spread = float(np.sqrt(np.mean(angle_deg(A[keep], np.tile(mean_dir, (keep.sum(), 1))) ** 2)))
            status = "ok" if (rms <= self.max_rms_deg and split <= self.max_split_half_deg
                              and spread >= self.min_los_spread_deg) else "weak"
            s.meta["spatial_estimate"] = {"status": status, "rms_deg": rms, "split_half_deg": split,
                                          "los_spread_deg": spread, "n": int(keep.sum()), "R": R}
            rec.report.append({"stage": "spatial_align", "stream": sid, "status": status, "rms_deg": rms,
                               "split_half_deg": split, "los_spread_deg": spread, "n_pairs": int(keep.sum())})
            if status == "ok":
                s.pose = Pose(R=R)
            else:
                rec.warnings.append(f"spatial_align: '{sid}' not applied (residual {rms:.2f} deg, split-half "
                                    f"disagreement {split:.2f} deg, target LOS spread {spread:.2f} deg)")
        return rec


@STAGES.register("label_transfer")
class LabelTransferStage:
    """Move boxes from labelled camera streams onto other streams' timestamps and pixel grids.

    Needs: both streams time-aligned (clock applied), both with pose (spatial_align or manifest) and intrinsics.
    Box centre goes through the line of sight (distant target); size is scaled by the focal-length ratio.
    """

    def __init__(self, sources=None, targets=None, method="cubic", max_gap_s=1.0, use_sources=None):
        self.use_sources = use_sources  # None = every label source (gt, interpolated, tracked...)
        self.sources = sources
        self.targets = targets
        self.method = method
        self.max_gap_s = max_gap_s

    def run(self, rec: Recording) -> Recording:
        srcs = self.sources or [k for k in rec.labels if len(rec.labels[k])]
        for tid in self.targets or [k for k in rec.streams if k not in srcs]:
            T = rec.streams[tid]
            if T.intrinsics is None or T.pose is None or not T.clock.applied:
                rec.warnings.append(f"label_transfer: target '{tid}' lacks intrinsics, pose or time alignment")
                continue
            parts = []
            for sid in srcs:
                S, lab = rec.streams[sid], rec.labels.get(sid)
                if lab is not None and self.use_sources is not None:
                    lab = lab.select(np.isin(lab.source, self.use_sources))
                if lab is None or not len(lab) or S.intrinsics is None or S.pose is None or not S.clock.applied:
                    rec.warnings.append(f"label_transfer: source '{sid}' unusable for '{tid}'")
                    continue
                lab_al = Box2DLabels(sid, S.clock.align_ns(lab.t_ns), lab.track_id, lab.xywh, lab.source,
                                     lab.confidence)
                tq = T.t_aligned_ns
                for track in np.unique(lab.track_id):
                    xywh, valid, bracket, _ = interp_boxes(lab_al, int(track), tq, self.method)
                    valid &= bracket <= self.max_gap_s
                    if not valid.any():
                        continue
                    conf = np.interp(tq[valid], lab_al.t_ns[lab_al.track_id == track],
                                     lab_al.confidence[lab_al.track_id == track])
                    ray_s = S.intrinsics.ray(xywh[valid, :2])
                    ray_t = (T.pose.R @ (S.pose.R.T @ ray_s.T)).T
                    z = ray_t[:, 2]
                    ok = z > 1e-6
                    Kt, Ks = T.intrinsics, S.intrinsics
                    u = Kt.fx * ray_t[ok, 0] / z[ok] + Kt.cx
                    v = Kt.fy * ray_t[ok, 1] / z[ok] + Kt.cy
                    w = xywh[valid, 2][ok] * Kt.fx / Ks.fx
                    h = xywh[valid, 3][ok] * Kt.fy / Ks.fy
                    idx = np.where(valid)[0][ok]
                    inside = (u >= 0) & (u < Kt.width) & (v >= 0) & (v < Kt.height)
                    n = int(inside.sum())
                    if n:
                        parts.append(Box2DLabels(tid, T.t_ns[idx][inside], np.full(n, track, np.int64),
                                                 np.column_stack([u, v, w, h])[inside],
                                                 np.full(n, "transferred", dtype="U12"), conf[ok][inside]))
                if not Kt_known(T) or not Kt_known(S):
                    rec.warnings.append(f"label_transfer: '{sid}'->'{tid}' used assumed (not given) intrinsics")
            if parts:
                new = Box2DLabels.concat(parts)
                # several sources may label the same target instant: keep the most confident one
                o = np.lexsort((-new.confidence, new.track_id, new.t_ns))
                new = new.select(o)
                first = np.concatenate([[True], (np.diff(new.t_ns) != 0) | (np.diff(new.track_id) != 0)])
                new = new.select(first)
                rec.labels[tid] = Box2DLabels.concat([rec.labels[tid], new]) if tid in rec.labels else new
                rec.report.append({"stage": "label_transfer", "target": tid, "n": int(len(new)), "sources": srcs})
        return rec


def Kt_known(stream) -> bool:  # noqa: N802
    return bool(stream.meta.get("intrinsics_known", True))
