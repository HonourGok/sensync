"""Label store helpers: labels from tracks, interpolation between sparse labels, the fill stage.

Labels live on the stream's *recorded* clock. Interpolation is per track id and only inside the span between
two labelled samples (no extrapolation). Every produced label carries a source and a confidence.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .registry import STAGES
from .schema import Box2DLabels, Recording, TrackStream


def labels_from_track(stream: TrackStream, track_id: int = 0, every: int | None = None,
                      source: str = "gt") -> Box2DLabels:
    """Boxes from a camera track that has data['uv'] and data['wh']. every=k keeps every k-th sample (sparse GT)."""
    if "wh" not in stream.data:
        raise ValueError(f"stream '{stream.id}' has no box sizes (data['wh']); declare columns w and h")
    idx = np.arange(0, stream.n, every or 1)
    xywh = np.column_stack([stream.data["uv"][idx], stream.data["wh"][idx]])
    return Box2DLabels(stream.id, stream.t_ns[idx], np.full(len(idx), track_id, np.int64), xywh,
                       np.full(len(idx), source, dtype="U12"), np.ones(len(idx)))


def _interpolator(method, t, y):
    if method == "linear" or len(t) < 3:
        return lambda q: np.column_stack([np.interp(q, t, y[:, k]) for k in range(y.shape[1])])
    if method == "pchip":
        return PchipInterpolator(t, y, axis=0)
    if method == "cubic":
        return CubicSpline(t, y, axis=0)
    raise ValueError(f"unknown interpolation method '{method}' (linear | pchip | cubic)")


def interp_boxes(lab: Box2DLabels, track_id: int, t_query_ns, method="pchip"):
    """Boxes of one track at t_query_ns, between its labelled samples.

    Returns (xywh (Q,4), valid (Q,), bracket_gap_s (Q,), nearest_s (Q,)): `bracket_gap_s` is the length of the
    labelled interval containing the query, `nearest_s` the distance to the closest labelled sample.
    """
    m = lab.track_id == track_id
    t = lab.t_ns[m]
    o = np.argsort(t, kind="stable")
    t = t[o]
    y = lab.xywh[m][o]
    keep = np.concatenate([[True], np.diff(t) > 0])  # one label per instant
    t, y = t[keep], y[keep]
    q = np.asarray(t_query_ns)
    if len(t) < 2:
        return np.full((len(q), 4), np.nan), np.zeros(len(q), bool), np.full(len(q), np.inf), np.full(len(q), np.inf)
    t0 = t[0]
    ts, qs = (t - t0) / 1e9, (q - t0) / 1e9
    valid = (qs >= ts[0]) & (qs <= ts[-1])
    out = np.full((len(q), 4), np.nan)
    out[valid] = _interpolator(method, ts, y)(qs[valid])
    j = np.clip(np.searchsorted(ts, qs, side="right"), 1, len(ts) - 1)
    bracket = ts[j] - ts[j - 1]
    nearest = np.minimum(np.abs(qs - ts[j - 1]), np.abs(ts[j] - qs))
    return out, valid, np.where(valid, bracket, np.inf), np.where(valid, nearest, np.inf)


@STAGES.register("label_fill")
class LabelFillStage:
    """Fill every timestamp of a labelled stream that has no label, by interpolating between its GT labels.

    Defaults come from bench/label_fill.py (synthetic, 30 Hz, hard manoeuvre, centre error vs noise-free truth):
    gap <=0.5 s -> 0.6-0.7 px (the labels' own noise); 1 s -> 0.9 px (cubic) vs 1.5 px (linear);
    3.3 s -> 8-11 px, i.e. ~3 box widths: not usable, so max_gap_s=1.0 leaves such intervals unlabelled.
    confidence = exp(-bracket_gap / conf_tau_s) is an ORDINAL score (more gap = less trust), not a probability.
    """

    def __init__(self, streams=None, method="cubic", max_gap_s=1.0, conf_tau_s=1.5, use_sources=("gt",)):
        self.streams = streams
        self.method = method
        self.max_gap_s = max_gap_s
        self.conf_tau_s = conf_tau_s
        self.use_sources = tuple(use_sources)  # derived boxes are never re-interpolated unless asked

    def run(self, rec: Recording) -> Recording:
        for sid in self.streams or list(rec.labels):
            lab, s = rec.labels.get(sid), rec.streams.get(sid)
            if lab is None or s is None or not len(lab):
                rec.warnings.append(f"label_fill: no labels for '{sid}'")
                continue
            parts = [lab]
            src = lab.select(np.isin(lab.source, self.use_sources))
            for tid in np.unique(lab.track_id):
                have = set(lab.t_ns[lab.track_id == tid].tolist())  # per track: another track's label does not fill this one
                todo = np.array([t for t in s.t_ns if int(t) not in have], dtype=np.int64)
                if not len(todo) or not (src.track_id == tid).any():
                    continue
                xywh, valid, bracket, _ = interp_boxes(src, int(tid), todo, self.method)
                ok = valid & (bracket <= self.max_gap_s)
                if ok.any():
                    n = int(ok.sum())
                    parts.append(Box2DLabels(sid, todo[ok], np.full(n, tid, np.int64), xywh[ok],
                                             np.full(n, "interpolated", dtype="U12"),
                                             np.exp(-bracket[ok] / self.conf_tau_s)))
            rec.labels[sid] = Box2DLabels.concat(parts)
            rec.report.append({"stage": "label_fill", "stream": sid, "gt": int(len(lab)),
                               "filled": int(len(rec.labels[sid]) - len(lab)), "method": self.method,
                               "max_gap_s": self.max_gap_s})
        return rec


@STAGES.register("labels_from_tracks")
class LabelsFromTracksStage:
    """Use camera tracks that carry box sizes as ground-truth labels (every=k: keep every k-th sample)."""

    def __init__(self, streams=None, every=1):
        self.streams = streams
        self.every = every

    def run(self, rec: Recording) -> Recording:
        for sid, s in rec.streams.items():
            if (self.streams is None or sid in self.streams) and isinstance(s, TrackStream) and "wh" in s.data:
                rec.labels[sid] = labels_from_track(s, every=self.every)
        return rec
