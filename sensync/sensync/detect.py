"""radar_detect: from raw radar scans (many points per timestamp) to ONE target detection per scan.

Written against MMAUD's `radar_enhanced_pcl` (V1): each scan is 160-630 rows but only ~15 % are distinct (the enhanced
output repeats points) and most distinct points are fixed returns from the scene. Method, no learning:
  1. static map: 0.4 m voxels occupied in more than `persist` of all scans (default 8 %) are scene, not target;
  2. per scan: distinct points (rounded to cm), drop those within `remove_r` of a static voxel;
  3. connected components (radius `cluster_r`); the largest with >= `min_pts` points -> its centroid is the detection.
Limits (measured on MMAUD V1 Mavic2/Mavic3, see README): detections exist in only ~15-30 % of scans, thresholds were
chosen on those two sequences (so their residuals are optimistic).
Measured on those sequences: the low rate is mostly geometry, not the detector: the drone sits ~40-48 deg above the radar
and the radar's vertical field of view ends at ~+14 deg, so in 70-80 % of scans nothing can be seen. `estimate_fov` learns the
field of view from the points themselves and `in_fov` says whether a known position is observable; "no detection" outside it
is not a miss. A global persistence map also erases a slow target (hovering for a while fills its voxels): the default
static map is therefore built per time block (a voxel is scene only if it is busy in >= `blocks_min` of `blocks` blocks).
`estimate_lag` finds the clock lag between the detections and a metric reference by jointly fitting the rigid transform.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .registry import STAGES
from .schema import Recording, TrackStream


def _angles(xyz):
    """Radar frame of the `radar_4d` driver: x right, y down, z forward. Returns azimuth, elevation (deg), range (m)."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return (np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(-y, np.hypot(x, z))), np.linalg.norm(xyz, axis=1))


def estimate_fov(xyz, q=0.5):
    """Field of view seen in the data: {'az': (lo, hi), 'el': (lo, hi), 'range': hi} from the q / 100-q percentiles of all points.
    A heuristic: a sparse sensor can hide the true edge; check against the data sheet when there is one."""
    az, el, r = _angles(np.unique(np.round(np.asarray(xyz, float), 2), axis=0))
    lo, hi = q, 100 - q
    return {"az": (float(np.percentile(az, lo)), float(np.percentile(az, hi))),
            "el": (float(np.percentile(el, lo)), float(np.percentile(el, hi))), "range": float(np.percentile(r, hi))}


def in_fov(fov, pos, margin_deg=0.0):
    """True where a position (N,3) in the radar frame is inside the field of view (so a detection could have happened)."""
    az, el, r = _angles(np.atleast_2d(np.asarray(pos, float)))
    return ((az >= fov["az"][0] + margin_deg) & (az <= fov["az"][1] - margin_deg) & (el >= fov["el"][0] + margin_deg)
            & (el <= fov["el"][1] - margin_deg) & (r <= fov["range"]))


def _static_voxels(scans, vox, method, persist, blocks, blocks_min):
    n = len(scans)
    if method == "global":
        occ = {}
        for u in scans:
            for k in set(map(tuple, np.floor(u / vox).astype(np.int64))):
                occ[k] = occ.get(k, 0) + 1
        keys = [k for k, c in occ.items() if c > persist * n]
    elif method == "blocks":
        blk = np.minimum(np.arange(n) * blocks // n, blocks - 1)
        size = np.bincount(blk, minlength=blocks)
        occ = {}
        for b, u in zip(blk, scans):
            for k in set(map(tuple, np.floor(u / vox).astype(np.int64))):
                occ.setdefault(k, np.zeros(blocks))[b] += 1
        keys = [k for k, a in occ.items() if ((a / np.maximum(size, 1)) > persist).sum() >= blocks_min]
    else:
        raise ValueError(f"static must be 'blocks' or 'global', got {method!r}")
    return np.array([(np.array(k) + 0.5) * vox for k in keys]).reshape(-1, 3)


def _point_ages(scans, ts_s):
    """Per scan: for each of its points the seconds it has been in the cloud without a gap (points keyed by cm-rounded coordinates)."""
    start, prev, out = {}, set(), []
    for t, u in zip(ts_s, scans):
        cur = set(map(tuple, u))
        for k in cur:
            if k not in prev:
                start[k] = t
        out.append(np.array([t - start[tuple(k)] for k in u]))
        prev = cur
    return out


def detect_scans(t_ns, xyz, vox=0.4, persist=0.08, remove_r=0.6, cluster_r=1.0, min_pts=3,
                 static="blocks", blocks=10, blocks_min=6, return_age=False, dedupe=False):
    """Returns (t_ns (M,), centroid (M,3), n_points (M,)) for the scans that have a detection.
    static="blocks": voxel is scene when busy (> persist of a block's scans) in >= blocks_min of `blocks` time blocks;
    static="global": busy in more than `persist` of all scans (the first version; erases a slow target).
    return_age=True adds a 4th output: seconds the target cluster's points (median) have been in the cloud without a gap. The MMAUD
    "enhanced" cloud accumulates points for ~3.5 s, so a detection describes the target ~1.5-2 s ago; that age is the clock lag, found
    without a reference. dedupe=True drops a scan whose content equals the previous one (64-66 % of MMAUD scans): they are repeats,
    not new measurements."""
    ts, start = np.unique(t_ns, return_index=True)
    bounds = np.append(start, len(t_ns))
    scans = [np.unique(np.round(xyz[a:b], 2), axis=0) for a, b in zip(bounds[:-1], bounds[1:])]
    stat = _static_voxels(scans, vox, static, persist, blocks, blocks_min)
    ages = _point_ages(scans, ts / 1e9) if return_age else None
    same = [False] + [len(scans[i]) == len(scans[i - 1]) and bool(np.array_equal(scans[i], scans[i - 1])) for i in range(1, len(scans))]
    tree = cKDTree(stat) if len(stat) else None
    T, C, N, A = [], [], [], []
    for si, (t, u) in enumerate(zip(ts, scans)):
        if dedupe and same[si]:
            continue
        au = ages[si] if return_age else None
        if tree is not None and len(u):
            keep = tree.query(u)[0] > remove_r
            u = u[keep]
            au = au[keep] if au is not None else None
        if len(u) < min_pts:
            continue
        pairs = cKDTree(u).query_pairs(cluster_r, output_type="ndarray")
        parent = list(range(len(u)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a, b in pairs:
            parent[find(a)] = find(b)
        roots = np.array([find(a) for a in range(len(u))])
        ur, cnt = np.unique(roots, return_counts=True)
        if cnt.max() >= min_pts:
            m = roots == ur[cnt.argmax()]
            T.append(t); C.append(u[m].mean(axis=0)); N.append(int(cnt.max()))
            if au is not None:
                A.append(float(np.median(au[m])))
    out = (np.array(T, np.int64), np.array(C).reshape(-1, 3), np.array(N, np.int64))
    return out + (np.array(A),) if return_age else out


def age_corrected_times(t_s, age_s, smooth_s=1.0):
    """t - age with the age smoothed (running median over ~smooth_s) and the result forced non-decreasing, so aligned time stays monotonic."""
    t_s, age_s = np.asarray(t_s, float), np.asarray(age_s, float)
    sm = np.array([np.median(age_s[(t_s >= t - smooth_s / 2) & (t_s <= t + smooth_s / 2)]) for t in t_s])
    return np.maximum.accumulate(t_s - sm)


@STAGES.register("radar_detect")
class RadarDetectStage:
    def __init__(self, streams=None, **kw):
        self.streams, self.kw = streams, kw

    def run(self, rec: Recording) -> Recording:
        for sid, S in rec.streams.items():
            if self.streams is not None and sid not in self.streams:
                continue
            if not isinstance(S, TrackStream) or "xyz" not in S.data or S.driver != "radar_4d":
                continue
            n_scans = len(np.unique(S.t_ns))
            if n_scans == len(S.t_ns):
                continue  # already one point per timestamp: nothing to cluster
            kw = dict(self.kw)
            stamp = kw.pop("stamp", "raw")
            if stamp not in ("raw", "age_corrected"):
                raise ValueError(f"stamp must be 'raw' or 'age_corrected', got {stamp!r}")
            res = detect_scans(S.t_ns, S.data["xyz"], return_age=True, **kw)
            t, c, n, age = res
            if len(t) < 30:
                rec.warnings.append(f"radar_detect: '{sid}': only {len(t)} of {n_scans} scans have a moving cluster; stream left unchanged")
                continue
            fov = estimate_fov(S.data["xyz"])
            if stamp == "age_corrected":
                t = np.round(age_corrected_times(t / 1e9, age) * 1e9).astype(np.int64)
            S.t_ns, S.data = t, {"xyz": c, "n_pts": n, "age_s": age}
            S.meta["detector"] = {"name": "radar_detect", "scans": int(n_scans), "detections": int(len(t)), "fov": fov,
                                  "stamp": stamp, "median_age_s": float(np.median(age)), **kw}
            rec.report.append({"stage": "radar_detect", "stream": sid, "scans": int(n_scans), "detections": int(len(t))})
        return rec


def _umeyama(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, mb - R @ ma


def fit_rigid(A, B, iters=6, floor=0.3):
    """Robust rotation + translation taking A onto B (both (N,3)): Umeyama refit on points within 2.5x the median residual."""
    keep = np.ones(len(A), bool)
    for _ in range(iters):
        R, t = _umeyama(A[keep], B[keep])
        e = np.linalg.norm(A @ R.T + t - B, axis=1)
        keep = e < max(np.median(e[keep]) * 2.5, floor)
    return R, t, e, keep


def estimate_lag(t_det_s, det_xyz, t_ref_s, ref_xyz, lags=None, thr=0.5, min_inliers=30):
    """Clock lag of the detections behind a metric reference (reference time = detection time - lag), joint with the unknown rigid
    transform between the two frames. For each candidate lag the reference is interpolated at t_det - lag, the transform is fitted
    robustly, and the lag with most inliers within `thr` metres wins. Returns {"lag_s", "inliers", "curve": [(lag, inliers, median_resid)]}.
    Both the transform and the lag come from the same detections (the fit can absorb part of a lag when the target hardly moves),
    so the curve is returned: a flat curve means "not observable"."""
    lags = np.arange(-2.0, 2.01, 0.1) if lags is None else np.asarray(lags, float)
    t_det_s, det_xyz = np.asarray(t_det_s, float), np.asarray(det_xyz, float)
    curve = []
    for lag in lags:
        tq = t_det_s - lag
        ok = (tq >= t_ref_s[0]) & (tq <= t_ref_s[-1])
        if ok.sum() < min_inliers:
            continue
        ref = np.column_stack([np.interp(tq[ok], t_ref_s, ref_xyz[:, k]) for k in range(3)])
        _, _, e, keep = fit_rigid(det_xyz[ok], ref)
        curve.append((float(lag), int((e < thr).sum()), float(np.median(e[keep]))))
    if not curve:
        return {"lag_s": float("nan"), "inliers": 0, "curve": []}
    best = max(curve, key=lambda c: (c[1], -c[2]))
    return {"lag_s": best[0], "inliers": best[1], "curve": curve}
