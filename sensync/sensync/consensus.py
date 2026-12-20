"""Common plane + label consensus.

The common plane is the reference sensor's frame, in line-of-sight terms: every box centre from every sensor is a
unit vector there (distant-target assumption, same as spatial_align). `consensus` moves the labels of several
sources onto one target stream *separately*, then fuses the candidates per instant:
  centre = confidence-weighted mean, size = median,
  agreement = largest centre distance between candidates (target px).
Single-target recordings only (track ids are per-sensor; there is no cross-sensor association yet).
Instants where candidates disagree by more than max_disagree_px are written with source 'disputed' and half the
confidence, so training/evaluation can drop them. Only one candidate -> the candidate's own source label is kept. Existing labels at the same instant win.
"""
from __future__ import annotations

import numpy as np

from .registry import STAGES
from .schema import Box2DLabels, Recording
from .spatial import LabelTransferStage


@STAGES.register("consensus")
class ConsensusStage:
    def __init__(self, target, sources, max_disagree_px=3.0, method="cubic", max_gap_s=1.0):
        self.target, self.sources = target, list(sources)
        self.max_disagree_px, self.method, self.max_gap_s = max_disagree_px, method, max_gap_s

    def run(self, rec: Recording) -> Recording:
        tid = self.target
        for sid in self.sources:
            lab = rec.labels.get(sid)
            if lab is not None and len(np.unique(lab.track_id)) > 1:
                rec.warnings.append(f"consensus: '{sid}' has several track ids; track ids are per-sensor and there is no "
                                    "cross-sensor association yet -> consensus refused (single-target recordings only)")
                return rec
        cands = []
        for sid in self.sources:
            tmp = Recording(rec.id, rec.streams, rec.reference, labels={k: v for k, v in rec.labels.items() if k == sid})
            LabelTransferStage(sources=[sid], targets=[tid], method=self.method, max_gap_s=self.max_gap_s).run(tmp)
            rec.warnings += [w for w in tmp.warnings if w not in rec.warnings]
            if tid in tmp.labels:
                c = tmp.labels[tid]
                cands.append(Box2DLabels(tid, c.t_ns, np.zeros(len(c), np.int64), c.xywh, c.source, c.confidence))  # one target
        if not cands:
            rec.warnings.append(f"consensus: no source could be moved onto '{tid}'")
            return rec
        t = np.concatenate([c.t_ns for c in cands])
        xywh = np.concatenate([c.xywh for c in cands]); conf = np.concatenate([c.confidence for c in cands])
        csrc = np.concatenate([c.source for c in cands])
        uniq, inv = np.unique(t, return_inverse=True)
        inv = inv.ravel()
        n = len(uniq)
        cnt = np.bincount(inv)
        w = np.bincount(inv, conf)
        wt = np.where(conf > 0, conf, 1e-9)  # all-zero confidences must not give NaN centres
        centre = np.column_stack([np.bincount(inv, wt * xywh[:, a]) / np.bincount(inv, wt) for a in range(2)])
        size = np.empty((n, 2)); spread = np.zeros(n); src = np.empty(n, dtype="U12")
        order = np.argsort(inv, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(cnt)])
        for g in range(n):
            m = order[bounds[g]:bounds[g + 1]]
            size[g] = np.median(xywh[m, 2:], axis=0)
            if len(m) > 1:
                p = xywh[m, :2]
                spread[g] = np.max(np.linalg.norm(p[:, None] - p[None], axis=2))
                src[g] = "consensus"
            else:
                src[g] = csrc[m[0]]  # a single candidate keeps its own source label
        disputed = spread > self.max_disagree_px
        src = np.where(disputed, "disputed", src)
        out = Box2DLabels(tid, uniq, np.zeros(n, np.int64), np.column_stack([centre, size]), src.astype("U12"),
                          np.where(disputed, 0.5, 1.0) * w / cnt)
        existing = rec.labels.get(tid)
        # existing labels (gt first) win over consensus at the same instant: never two boxes for one (time, track)
        rec.labels[tid] = Box2DLabels.merge([existing, out]) if existing is not None and len(existing) else out
        rec.report.append({"stage": "consensus", "target": tid, "sources": self.sources, "n": int(len(out)),
                           "disputed": int(disputed.sum()), "single_source": int((cnt == 1).sum()),
                           "median_spread_px": float(np.median(spread[cnt > 1])) if (cnt > 1).any() else None})
        return rec
