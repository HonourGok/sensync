"""Common timeline: every track stream interpolated onto one set of reference-clock times ("senkron" output).

This returns *state estimates at the requested times*, not new measurements: values between two samples are
interpolated, and wherever a sensor has a gap longer than max_gap_s (or no reliable clock) the entry is NaN.
"""
from __future__ import annotations

import numpy as np

from .registry import STAGES
from .schema import Recording, TrackStream


def common_timeline(rec: Recording, rate_hz: float, max_gap_s: float = 0.5, t_start_ns=None, t_end_ns=None):
    """Returns {'t_ns': (Q,), '<stream id>': {key: (Q, k) array with NaN where undefined}} on the reference clock."""
    use = {sid: s for sid, s in rec.streams.items() if isinstance(s, TrackStream) and s.clock.applied}
    if not use:
        raise ValueError("no track stream with an applied clock; run time_align first")
    lo = max(int(s.t_aligned_ns[0]) for s in use.values()) if t_start_ns is None else int(t_start_ns)
    hi = min(int(s.t_aligned_ns[-1]) for s in use.values()) if t_end_ns is None else int(t_end_ns)
    if hi <= lo:
        raise ValueError("selected streams do not overlap in time")
    q = np.arange(lo, hi, int(round(1e9 / rate_hz)), dtype=np.int64)
    out = {"t_ns": q}
    for sid, s in use.items():
        t = s.t_aligned_ns
        keep = np.concatenate([[True], np.diff(t) > 0])
        ts = (t[keep] - lo) / 1e9
        qs = (q - lo) / 1e9
        j = np.clip(np.searchsorted(ts, qs), 1, len(ts) - 1)
        ok = (qs >= ts[0]) & (qs <= ts[-1]) & ((ts[j] - ts[j - 1]) <= max_gap_s)
        entry = {}
        for key, arr in s.data.items():
            a = arr[keep]
            a = a.reshape(len(a), -1)
            col = np.column_stack([np.interp(qs, ts, a[:, k]) for k in range(a.shape[1])])
            col[~ok] = np.nan
            entry[key] = col
        out[sid] = entry
    for sid, s in rec.streams.items():
        if sid not in use:
            rec.warnings.append(f"common_timeline: '{sid}' left out (not a track stream or clock not applied)")
    return out


@STAGES.register("resample")
class ResampleStage:
    def __init__(self, rate_hz=30.0, max_gap_s=0.5):
        self.rate_hz, self.max_gap_s = rate_hz, max_gap_s

    def run(self, rec: Recording) -> Recording:
        rec.timeline = common_timeline(rec, self.rate_hz, self.max_gap_s)
        return rec
