"""stabilize: remove the camera's own image motion from multi-target detections before they are associated.

A panning/shaking camera moves ALL targets by the same image translation between frames; a constant-velocity association model
then sees abrupt velocity changes and swaps identities. Per timestamp the common translation to the previous timestamp is the mode of
the displacement vectors of all detection pairs closer than `max_shift_px` (histogram vote, 2 px bins), refined by the median of the
pairs agreeing with it; the translations are accumulated and subtracted. Pure image translation is the small-rotation approximation
of a rotating camera; zoom, roll and parallax are not modelled. With fewer than `min_pairs` agreeing pairs the previous translation
is repeated (flagged in meta). Original pixels stay in data['uv_raw'].
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..registry import STAGES
from ..schema import Recording, TrackStream


def frame_shift(A, B, max_shift_px=40.0, bin_px=2.0, min_pairs=4, agree_px=3.0):
    """Translation (2,) taking points A (n,2) to their positions in B (m,2), or None. Returns (shift, n_agreeing)."""
    if len(A) < 2 or len(B) < 2:
        return None, 0
    pairs = cKDTree(A).query_ball_tree(cKDTree(B), max_shift_px)
    d = np.array([B[j] - A[i] for i, js in enumerate(pairs) for j in js])
    if len(d) < min_pairs:
        return None, 0
    nb = int(2 * max_shift_px / bin_px) + 1
    H, ex, ey = np.histogram2d(d[:, 0], d[:, 1], bins=nb, range=[[-max_shift_px, max_shift_px]] * 2)
    # smooth the vote by a 3x3 box so a shift falling between bins is not split
    Hs = sum(np.roll(np.roll(H, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1))
    i, j = np.unravel_index(int(np.argmax(Hs)), Hs.shape)
    m = np.array([(ex[i] + ex[i + 1]) / 2, (ey[j] + ey[j + 1]) / 2])
    ok = np.linalg.norm(d - m, axis=1) < agree_px
    if ok.sum() < min_pairs:
        return None, int(ok.sum())
    return np.median(d[ok], axis=0), int(ok.sum())


@STAGES.register("stabilize")
class StabilizeStage:
    def __init__(self, streams=None, max_shift_px=40.0, min_pairs=4):
        self.streams, self.max_shift_px, self.min_pairs = streams, max_shift_px, min_pairs

    def run(self, rec: Recording) -> Recording:
        for sid, S in rec.streams.items():
            if self.streams is not None and sid not in self.streams:
                continue
            if not isinstance(S, TrackStream) or "uv" not in S.data or "uv_raw" in S.data:
                continue
            t = S.t_ns
            ts, start = np.unique(t, return_index=True)
            if len(ts) == len(t):
                continue  # one detection per timestamp: no common motion to estimate
            bounds = np.append(start, len(t))
            uv = S.data["uv"].astype(float)
            cum = np.zeros(2); out = uv.copy(); held = 0; last = np.zeros(2); shifts = [np.zeros(2)]
            prev = uv[bounds[0]:bounds[1]]
            out[bounds[0]:bounds[1]] = prev
            for a, b in zip(bounds[1:-1], bounds[2:]):
                cur = uv[a:b]
                sh, n = frame_shift(prev, cur, self.max_shift_px, min_pairs=self.min_pairs)
                if sh is None:
                    sh, held = last, held + 1
                last = sh; cum = cum + sh
                out[a:b] = cur - cum
                shifts.append(sh); prev = cur
            S.data["uv_raw"] = uv; S.data["uv"] = out
            S.meta["stabilize"] = {"frames": int(len(ts)), "held": int(held), "max_shift_px": self.max_shift_px,
                                   "shifts_px": np.array(shifts)}
            rec.report.append({"stage": "stabilize", "stream": sid, "frames": int(len(ts)), "held": int(held)})
        return rec
