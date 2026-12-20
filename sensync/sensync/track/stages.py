"""track_fill: fill the unlabelled instants of a labelled stream with a smoothed track that also uses the other
sensors' target tracks (moved onto the target's pixel plane through the line of sight).

Why: interpolating two labels 3.3 s apart is a guess (bench/label_fill.py: ~3 box widths of error on a hard
manoeuvre). If another sensor saw the target in between, the filled box can be pinned by real measurements.
What it cannot do: invent information. With a single sparse sensor it is as good (or bad) as interpolation, and
the posterior std says so: filled boxes with std > max_std_px are NOT written.
"""
from __future__ import annotations

import numpy as np

from ..registry import STAGES
from ..schema import Box2DLabels, Recording, TrackStream
from .kalman import smooth_track


def project_to_target(rec: Recording, src_id: str, tgt_id: str):
    """Source track stream -> (t_aligned_s, uv in target pixels, scale target_px_per_source_px) or None."""
    S, T = rec.streams[src_id], rec.streams[tgt_id]
    if not isinstance(S, TrackStream) or S.intrinsics is None or S.pose is None or not S.clock.applied:
        return None
    if T.intrinsics is None or T.pose is None:
        return None
    uv = S.data["uv"]
    ok = np.isfinite(uv).all(axis=1)
    ray = np.full((len(uv), 3), np.nan)
    ray[ok] = S.intrinsics.ray(uv[ok])
    ray_t = (T.pose.R @ (S.pose.R.T @ ray.T)).T
    z = ray_t[:, 2]
    good = ok & (z > 1e-6)
    Kt = T.intrinsics
    u = Kt.fx * ray_t[good, 0] / z[good] + Kt.cx
    v = Kt.fy * ray_t[good, 1] / z[good] + Kt.cy
    return S.t_aligned_ns[good] / 1e9, np.column_stack([u, v]), Kt.fx / S.intrinsics.fx


@STAGES.register("track_fill")
class TrackFillStage:
    """Parameters: target (labelled stream id), sources (other track streams; default: all usable),
    sigma_px {stream_id: 1-sigma in that stream's pixels}, default_sigma_px, sigma_label_px (GT box-centre noise),
    align_floor_px (extra uncertainty for imperfect time/rotation alignment, added in quadrature),
    max_std_px (do not write boxes whose posterior std exceeds this; also the scale of the confidence),
    use_sources (label sources used as measurements; default only 'gt' so derived boxes never feed back).
    Other sensors are used only when the labels hold ONE track id (track ids are per-sensor namespaces and there is
    no cross-sensor association yet) and the target's own clock is applied."""

    def __init__(self, target, sources=None, sigma_px=None, default_sigma_px=1.0, sigma_label_px=0.7,
                 align_floor_px=0.3, max_std_px=3.0, max_extrapolate_s=0.0, use_sources=("gt",)):
        self.use_sources = tuple(use_sources)
        self.target, self.sources = target, sources
        self.sigma_px = sigma_px or {}
        self.default_sigma_px = default_sigma_px
        self.sigma_label_px = sigma_label_px
        self.align_floor_px = align_floor_px
        self.max_std_px = max_std_px
        self.max_extrapolate_s = max_extrapolate_s

    def run(self, rec: Recording) -> Recording:
        tid = self.target
        T, lab = rec.streams.get(tid), rec.labels.get(tid)
        if T is None or lab is None or not len(lab):
            rec.warnings.append(f"track_fill: '{tid}' has no labels")
            return rec
        meas_lab = lab.select(np.isin(lab.source, self.use_sources))
        if not len(meas_lab):
            rec.warnings.append(f"track_fill: '{tid}' has no labels with source in {self.use_sources}")
            return rec
        ids = np.unique(meas_lab.track_id)
        used, meas = [], {}
        use_others = len(ids) == 1 and self.sources != []
        if use_others and not T.clock.applied:
            rec.warnings.append(f"track_fill: clock of '{tid}' is not applied (status {T.clock.status}); other sensors ignored")
            use_others = False
        if use_others:
            for sid in (self.sources if self.sources is not None else [k for k in rec.streams if k != tid]):
                p = project_to_target(rec, sid, tid) if sid in rec.streams else None
                if p is None:
                    rec.warnings.append(f"track_fill: source '{sid}' not usable for '{tid}' (needs track, intrinsics, pose, time alignment)")
                    continue
                ts, uv, scale = p
                sg = np.hypot(self.sigma_px.get(sid, self.default_sigma_px) * scale, self.align_floor_px)
                meas[sid] = (ts, uv, np.full(len(ts), sg))
                used.append(sid)
        elif len(ids) > 1 and self.sources:
            rec.warnings.append("track_fill: several track ids -> other sensors are not associated yet; using the labels only")
        new, self.last = [], {}
        n_todo = 0
        for track in ids:
            have = set(lab.t_ns[lab.track_id == track].tolist())  # per track
            todo = np.array([i for i, t in enumerate(T.t_ns) if int(t) not in have], dtype=np.int64)
            n_todo += len(todo)
            if not len(todo):
                continue
            tq = T.t_aligned_ns[todo] / 1e9
            m = meas_lab.track_id == track
            tl, xywh = (meas_lab.t_ns[m] - T.clock.offset_ns) / 1e9, meas_lab.xywh[m]
            if len(tl) + sum(len(v[0]) for v in meas.values()) < 3:
                continue
            parts = [(tl, xywh[:, :2], np.full(len(tl), self.sigma_label_px))] + list(meas.values())
            ts = np.concatenate([p[0] for p in parts]); z = np.concatenate([p[1] for p in parts])
            sg = np.concatenate([p[2] for p in parts])
            o = np.argsort(ts, kind="stable")
            r = smooth_track(ts[o], z[o], sg[o], tq)
            lo, hi = ts.min() - self.max_extrapolate_s, ts.max() + self.max_extrapolate_s
            ok = (tq >= lo) & (tq <= hi) & (r["std"] <= self.max_std_px)
            if not ok.any():
                continue
            # box size: slow quantity, taken from the labels (linear interpolation), not from other sensors
            order = np.argsort(tl); tl_s = tl[order]
            wh = np.column_stack([np.interp(tq[ok], tl_s, xywh[order, 2]), np.interp(tq[ok], tl_s, xywh[order, 3])])
            n = int(ok.sum())
            conf = np.exp(-0.5 * (r["std"][ok] / self.max_std_px) ** 2)
            new.append(Box2DLabels(tid, T.t_ns[todo][ok], np.full(n, track, np.int64), np.column_stack([r["mean"][ok], wh]),
                                   np.full(n, "tracked", dtype="U12"), conf))
            self.last[int(track)] = {"idx": todo[ok], "std": r["std"][ok], "q": r["q"]}
        if new:
            rec.labels[tid] = Box2DLabels.concat([lab] + new)
        filled = int(sum(len(x) for x in new))
        rec.report.append({"stage": "track_fill", "target": tid, "sources": used, "filled": filled,
                           "unfilled": n_todo - filled, "max_std_px": self.max_std_px})
        return rec
