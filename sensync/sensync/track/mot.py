"""associate_tracks: several targets, several sensors, one set of identities (causal / online).

Every measurement of every track stream is a line of sight in the reference frame (tangent-plane angles in mrad).
Measurements are processed in time order, one (sensor, timestamp) group at a time:
  predict all tracks -> assign group measurements to CONFIRMED tracks (global nearest neighbour, Hungarian, cost =
  Mahalanobis^2 + log det so a precise track beats a diffuse coasting one) -> leftovers to TENTATIVE tracks -> leftovers
  start new tentative tracks. A tentative track needs `n_confirm` hits (clutter does not repeat); a confirmed track coasts
  up to `max_coast_s` with no measurement (that is the handoff: another sensor's detection can pick it up).
Filtering and association use only past data, BUT the final labelling is offline: tracks that end up with fewer than `prune_hits`
measurements are erased afterwards, and a track's first measurements get its id retroactively once it is confirmed (an online system
would output -1 for them). Scores from `assign` are therefore offline numbers, not what a real-time system would show.
Limits: constant-velocity model (a coasting track drifts and its covariance grows quickly: after seconds of blindness
the identity of a returning target is a guess); no appearance cues; sensors must already be time/rotation aligned.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..registry import DRIVERS, STAGES
from ..schema import Recording, TrackStream
from .fuse import _basis


@dataclass
class MotTrack:
    id: int
    t: list = field(default_factory=list)       # update times (aligned s)
    ab: list = field(default_factory=list)      # filtered position (mrad)
    sensor: list = field(default_factory=list)  # which stream updated it
    confirmed: bool = False


@dataclass
class MotResult:
    tracks: dict                 # id -> MotTrack (confirmed ones have confirmed=True)
    assign: dict                 # stream id -> int array: track id of every sample (-1 none); OFFLINE (merged, pruned, early samples relabelled)
    centre: np.ndarray
    basis: tuple
    assign_online: dict = field(default_factory=dict)  # same, as a real-time system would have output it: the id of the track the
    #                              sample was given to if that track was already confirmed at that moment, else -1; never revised


class _KF:
    __slots__ = ("x", "P", "t", "hits", "last_hit", "tr", "sg")

    def __init__(self, z, t, sg, v_max, tr):
        self.x = np.array([z, [0.0, 0.0]])
        self.P = np.diag([sg * sg, v_max * v_max])
        self.t, self.hits, self.last_hit, self.tr, self.sg = t, 1, t, tr, sg

    def predict(self, t, q):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = q * q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def update(self, z, sg):
        S = self.P[0, 0] + sg * sg
        K = self.P[:, 0] / S
        self.x = self.x + np.outer(K, z - self.x[0])
        self.P = self.P - np.outer(K, self.P[0])
        self.P = 0.5 * (self.P + self.P.T)


@STAGES.register("associate_tracks")
class AssociateTracksStage:
    def __init__(self, streams=None, sigma_px=None, default_sigma_px=1.0, floor_mrad=0.3, q_mrad=50.0, gate_d2=13.8,
                 n_confirm=3, tent_timeout_s=0.5, max_coast_s=60.0, v_max=200.0, prune_coast_s=2.0, prune_hits=30, merge_checks=5, merge_dt_s=0.05, merge_max_coast_s=0.2):
        self.streams, self.sigma_px = streams, sigma_px or {}
        self.default_sigma_px, self.floor_mrad, self.q, self.gate = default_sigma_px, floor_mrad, q_mrad, gate_d2
        self.n_confirm, self.tent_timeout_s, self.max_coast_s, self.v_max = n_confirm, tent_timeout_s, max_coast_s, v_max
        # a confirmed track with few hits in its whole life that has now been silent for prune_coast_s is clutter that
        # got lucky: a real target has thousands of hits. Without this, such tracks coast with ever larger gates and
        # swallow real detections (measured in bench/multi_target.py).
        self.prune_coast_s, self.prune_hits = prune_coast_s, prune_hits
        # two confirmed tracks that sit on the same spot with the same velocity for merge_checks consecutive checks are one
        # target (an outlier detection started a second track which later got confirmed): keep the older, relabel.
        self.merge_checks, self.merge_dt_s, self.merge_max_coast_s = merge_checks, merge_dt_s, merge_max_coast_s

    def run(self, rec: Recording) -> Recording:
        names, T, D, SG, ROW, SID = [], [], [], [], [], []
        for sid, S in rec.streams.items():
            if self.streams is not None and sid not in self.streams:
                continue
            if not isinstance(S, TrackStream) or S.pose is None or not S.clock.applied or S.intrinsics is None:
                continue
            d = DRIVERS[S.driver]().los(S)
            ok = np.where(np.isfinite(d).all(axis=1))[0]
            est = S.meta.get("spatial_estimate") or {}
            floor = max(self.floor_mrad, np.deg2rad(est.get("split_half_deg") or 0.0) * 1e3)
            sg = np.hypot(self.sigma_px.get(sid, self.default_sigma_px) / (0.5 * (S.intrinsics.fx + S.intrinsics.fy)) * 1e3, floor)
            T.append(S.t_aligned_ns[ok] / 1e9); D.append((S.pose.R.T @ d[ok].T).T); SG.append(np.full(len(ok), sg))
            ROW.append(ok); SID.append(np.full(len(ok), len(names))); names.append(sid)
        if not names:
            rec.warnings.append("associate_tracks: no usable stream (needs track, pose, applied clock, intrinsics)")
            return rec
        t = np.concatenate(T); d = np.concatenate(D); sg = np.concatenate(SG); row = np.concatenate(ROW); sidx = np.concatenate(SID)
        c = d.mean(axis=0); c /= np.linalg.norm(c)
        e1, e2 = _basis(c)
        den = d @ c
        z = np.column_stack([d @ e1 / den, d @ e2 / den]) * 1e3
        order = np.lexsort((sidx, t))
        assign = {n: np.full(rec.streams[n].n, -1, np.int64) for n in names}
        online = {n: np.full(rec.streams[n].n, -1, np.int64) for n in names}
        tracks, live, nid = {}, [], 0
        alias, close_count, last_merge = {}, {}, -1e9
        i, n = 0, len(order)
        while i < n:
            j = i
            k0 = order[i]
            while j < n and t[order[j]] == t[k0] and sidx[order[j]] == sidx[k0]:
                j += 1
            g = order[i:j]; i = j
            tt = t[k0]
            for tr in live:
                tr.predict(tt, self.q)
            # drop dead tracks
            live = [tr for tr in live if not ((not tr.tr.confirmed and tt - tr.last_hit > self.tent_timeout_s) or
                                              (tr.tr.confirmed and tt - tr.last_hit > self.max_coast_s) or
                                              (tr.tr.confirmed and tt - tr.last_hit > self.prune_coast_s and tr.hits < self.prune_hits))]
            free = list(range(len(g)))
            for stage_confirmed in (True, False):
                cand = [tr for tr in live if tr.tr.confirmed == stage_confirmed]
                if not cand or not free:
                    continue
                C = np.full((len(cand), len(free)), 1e6)
                for a, tr in enumerate(cand):
                    for b, m in enumerate(free):
                        gi = g[m]
                        S = tr.P[0, 0] + sg[gi] ** 2
                        d2 = float(np.sum((z[gi] - tr.x[0]) ** 2) / S)
                        if d2 <= self.gate:
                            C[a, b] = d2 + 2.0 * np.log(S)
                ra, cb = linear_sum_assignment(C)
                used = set()
                for a, b in zip(ra, cb):
                    if C[a, b] >= 1e6:
                        continue
                    tr, gi = cand[a], g[free[b]]
                    tr.update(z[gi], sg[gi]); tr.hits += 1; tr.last_hit = tt; tr.sg = sg[gi]
                    if not tr.tr.confirmed and tr.hits >= self.n_confirm:
                        tr.tr.confirmed = True
                    tr.tr.t.append(tt); tr.tr.ab.append(tr.x[0].copy()); tr.tr.sensor.append(names[sidx[gi]])
                    assign[names[sidx[gi]]][row[gi]] = tr.tr.id
                    online[names[sidx[gi]]][row[gi]] = tr.tr.id if tr.tr.confirmed else -1
                    used.add(b)
                free = [m for b, m in enumerate(free) if b not in used]
            for m in free:
                gi = g[m]
                mt = MotTrack(nid); tracks[nid] = mt; nid += 1
                kf = _KF(z[gi], tt, sg[gi], self.v_max, mt)
                mt.t.append(tt); mt.ab.append(z[gi].copy()); mt.sensor.append(names[sidx[gi]])
                assign[names[sidx[gi]]][row[gi]] = mt.id
                live.append(kf)
            if tt - last_merge >= self.merge_dt_s:
                last_merge = tt
                conf = [tr for tr in live if tr.tr.confirmed]
                seen_pairs = set()
                for ai in range(len(conf)):
                    for bi in range(ai + 1, len(conf)):
                        A, B = conf[ai], conf[bi]
                        key = (A.tr.id, B.tr.id)
                        if tt - A.last_hit > self.merge_max_coast_s or tt - B.last_hit > self.merge_max_coast_s:
                            continue  # a coasting track's variance has grown: 'same spot to within the noise' means nothing then
                        dp = A.x[0] - B.x[0]
                        dv = A.x[1] - B.x[1]
                        # same spot to within the measurement noise (two tracks that split one noise cloud sit a few
                        # sigma apart), and the same velocity
                        near = (np.sum(dp**2) / (A.P[0, 0] + B.P[0, 0] + A.sg**2 + B.sg**2) < 4.0 and
                                np.sum(dv**2) / (A.P[1, 1] + B.P[1, 1] + 100.0) < 4.0)
                        if near:
                            seen_pairs.add(key)
                            close_count[key] = close_count.get(key, 0) + 1
                            if close_count[key] >= self.merge_checks:
                                keep, drop = (A, B) if A.hits >= B.hits else (B, A)
                                alias[drop.tr.id] = keep.tr.id
                                drop.tr.confirmed = False
                                live = [x for x in live if x is not drop]
                                conf = [x for x in conf if x is not drop]
                                seen_pairs.discard(key)
                                break
                close_count = {k: v for k, v in close_count.items() if k in seen_pairs}
        # a measurement assigned to a track that never got confirmed is not an identity: unassign it
        def root(i):
            while i in alias:
                i = alias[i]
            return i
        for nme in names:
            a = assign[nme]
            for old in alias:
                a[a == old] = root(old)
        for old in alias:  # the survivor owns the dropped track's history
            tracks[root(old)].t += tracks[old].t; tracks[root(old)].ab += tracks[old].ab; tracks[root(old)].sensor += tracks[old].sensor
        dead = {k for k, v in tracks.items() if (not v.confirmed and k not in alias) or k in alias or len(v.t) < self.prune_hits}
        for nme in names:
            a = assign[nme]
            a[np.isin(a, list(dead))] = -1
        tracks = {k: v for k, v in tracks.items() if k not in dead}
        rec.mot = MotResult(tracks, assign, c, (e1, e2), online)
        rec.report.append({"stage": "associate_tracks", "streams": names, "confirmed_tracks": len(tracks)})
        return rec
