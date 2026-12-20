"""Image-plane (geometric) alignment between two cameras that watch the same target, e.g. RGB -> thermal IR.

Why this module exists
----------------------
Two co-located cameras with different lenses, resolutions and zoom do not share pixel coordinates. Simply resizing
one image onto the other is wrong (on Anti-UAV RGB-T: 46 px median centre error, 0.8 % of transferred boxes reach
IoU 0.5). The map between the two image planes must be estimated, and checked on data it was not fitted to.

What is estimated
-----------------
1. A static map  dst = f(src)  of one of four kinds (similarity, affine, homography, quadratic polynomial), fitted
   with RANSAC + least-squares refinement on target correspondences (same target seen by both cameras at the same
   frame). The kind is chosen by time-blocked cross-validation, not by training error.
2. A slowly varying residual offset c(t) on top of the static map (frame timing jitter between the two cameras,
   gimbal motion, lens effects that the static map cannot hold). `OffsetTracker` estimates it from recent residuals,
   causally (usable online) or centred (offline, e.g. for label transfer).

Correspondences can come from labels (offline calibration / ground truth for testing) or from each camera's own
detector (`self_calibrate`, no labels needed). Background image registration is NOT used: on sky-dominated
cross-modal frames it was measured to make the error worse (see FINDINGS).

Distant target assumption: parallax between the two cameras is ignored (as in `spatial.py`).
All coordinates are pixels, boxes are (x, y, w, h) with (x, y) the top-left corner.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

KINDS = ("translation", "similarity", "affine", "homography", "quadratic")
_MIN_PTS = {"translation": 1, "similarity": 2, "affine": 3, "homography": 4, "quadratic": 6}


# ----------------------------------------------------------------------------------------------------------- maps
@dataclass
class ImageMap:
    kind: str
    params: np.ndarray            # 3x3 matrix for linear kinds, (6,2) weights for quadratic
    src_mu: np.ndarray = field(default_factory=lambda: np.zeros(2))
    src_sd: np.ndarray = field(default_factory=lambda: np.ones(2))

    def apply(self, pts):
        p = np.asarray(pts, float).reshape(-1, 2)
        if self.kind == "quadratic":
            return _quad_feats((p - self.src_mu) / self.src_sd) @ self.params
        q = np.column_stack([p, np.ones(len(p))]) @ self.params.T
        return q[:, :2] / q[:, 2:3]

    def apply_boxes(self, boxes):
        """Map (x, y, w, h) boxes: centre through the map, size through the local scale (Jacobian at the centre)."""
        b = np.asarray(boxes, float).reshape(-1, 4)
        c = b[:, :2] + b[:, 2:] / 2
        cm = self.apply(c)
        eps = 1.0
        sx = np.linalg.norm(self.apply(c + [eps, 0]) - cm, axis=1) / eps
        sy = np.linalg.norm(self.apply(c + [0, eps]) - cm, axis=1) / eps
        wh = b[:, 2:] * np.column_stack([sx, sy])
        return np.column_stack([cm - wh / 2, wh])

    @property
    def matrix(self):
        if self.kind == "quadratic":
            raise ValueError("quadratic map has no 3x3 matrix; use apply() or warp_grid()")
        return self.params

    @property
    def scale(self):
        """Mean local scale at the source-point centroid (dst px per src px)."""
        c = self.src_mu.reshape(1, 2)
        a = self.apply(c)
        return float((np.linalg.norm(self.apply(c + [1, 0]) - a) + np.linalg.norm(self.apply(c + [0, 1]) - a)) / 2)

    def warp_grid(self, dst_shape, src_shape, offset=(0.0, 0.0), iters=4):
        """For image warping: for every dst pixel, the src pixel it comes from (map_x, map_y float32 arrays, as
        used by cv2.remap). `offset` is a residual dst-space correction (OffsetTracker output) applied first."""
        H, W = dst_shape
        yy, xx = np.mgrid[0:H, 0:W].astype(float)
        d = np.column_stack([xx.ravel() - offset[0], yy.ravel() - offset[1]])
        if self.kind == "quadratic":
            s = _invert_numeric(self, d, iters)
        else:
            q = np.column_stack([d, np.ones(len(d))]) @ np.linalg.inv(self.params).T
            s = q[:, :2] / q[:, 2:3]
        return s[:, 0].reshape(H, W).astype(np.float32), s[:, 1].reshape(H, W).astype(np.float32)


def _invert_numeric(m: ImageMap, d, iters):
    lin = fit_image_map(m.apply(_grid_like(m)), _grid_like(m), "affine", ransac=False)[0]
    s = lin.apply(d)
    for _ in range(iters):  # Newton-like fixed point using the local affine inverse
        s = s + (lin.apply(d) - lin.apply(m.apply(s)))
    return s


def _grid_like(m: ImageMap):
    g = np.linspace(-2, 2, 9)
    gx, gy = np.meshgrid(g, g)
    return np.column_stack([gx.ravel(), gy.ravel()]) * m.src_sd + m.src_mu


def _quad_feats(p):
    x, y = p[:, 0], p[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def _hartley(p):
    mu = p.mean(0)
    s = np.sqrt(2) / max(np.mean(np.linalg.norm(p - mu, axis=1)), 1e-9)
    return np.array([[s, 0, -s * mu[0]], [0, s, -s * mu[1]], [0, 0, 1.0]])


def _fit_exact(src, dst, kind, prior_linear=None):
    """Least-squares fit of one kind to all given points (no outlier handling)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if kind == "translation":
        L = np.eye(2) if prior_linear is None else np.asarray(prior_linear, float)
        t = np.mean(dst - src @ L.T, axis=0)
        M = np.eye(3)
        M[:2, :2] = L
        M[:2, 2] = t
        return ImageMap("translation", M)
    if kind == "similarity":  # Umeyama
        ms, md = src.mean(0), dst.mean(0)
        a, b = src - ms, dst - md
        U, S, Vt = np.linalg.svd(b.T @ a / len(src))
        D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
        var = np.mean(np.sum(a * a, axis=1))
        s = np.trace(np.diag(S) @ D) / max(var, 1e-12)
        M = np.eye(3)
        M[:2, :2] = s * R
        M[:2, 2] = md - s * R @ ms
        return ImageMap("similarity", M)
    if kind == "affine":
        X = np.column_stack([src, np.ones(len(src))])
        P = np.linalg.lstsq(X, dst, rcond=None)[0]  # (3,2)
        M = np.eye(3)
        M[:2, :] = P.T
        return ImageMap("affine", M)
    if kind == "homography":  # normalised DLT
        Ts, Td = _hartley(src), _hartley(dst)
        s = np.column_stack([src, np.ones(len(src))]) @ Ts.T
        d = np.column_stack([dst, np.ones(len(dst))]) @ Td.T
        x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
        o, z = np.ones_like(x), np.zeros_like(x)
        rows = np.empty((2 * len(x), 9))
        rows[0::2] = np.column_stack([-x, -y, -o, z, z, z, u * x, u * y, u])
        rows[1::2] = np.column_stack([z, z, z, -x, -y, -o, v * x, v * y, v])
        _, _, Vt = np.linalg.svd(rows, full_matrices=len(rows) < 9)  # need the null vector for 4 points
        Hn = Vt[-1].reshape(3, 3)
        H = np.linalg.inv(Td) @ Hn @ Ts
        return ImageMap("homography", H / H[2, 2])
    if kind == "quadratic":
        mu, sd = src.mean(0), src.std(0) + 1e-9
        W = np.linalg.lstsq(_quad_feats((src - mu) / sd), dst, rcond=None)[0]
        return ImageMap("quadratic", W, mu, sd)
    raise ValueError(f"unknown kind {kind!r}; one of {KINDS}")


def fit_image_map(src, dst, kind="similarity", thresh_px=6.0, iters=500, ransac=True, prior_linear=None, seed=0):
    """Robust fit dst ~= f(src). RANSAC on minimal samples, then iterative least-squares on the inliers.

    Returns (ImageMap, inlier_mask). `thresh_px` is in dst pixels. For kind="translation" the linear part is fixed
    to `prior_linear` (2x2, default identity) — used when the target barely moves and scale is not observable.
    """
    src = np.asarray(src, float).reshape(-1, 2)
    dst = np.asarray(dst, float).reshape(-1, 2)
    ok = np.isfinite(src).all(1) & np.isfinite(dst).all(1)
    n_min = _MIN_PTS[kind]
    if ok.sum() < max(n_min, 2 if kind != "translation" else 1):
        raise ValueError(f"need at least {n_min} finite correspondences for {kind}, got {int(ok.sum())}")
    S, D = src[ok], dst[ok]
    best = np.ones(len(S), bool)
    if ransac and len(S) > n_min:
        rng = np.random.default_rng(seed)
        best_n, best_err = -1, np.inf
        for _ in range(iters):
            idx = rng.choice(len(S), n_min, replace=False)
            try:
                m = _fit_exact(S[idx], D[idx], kind, prior_linear)
            except (np.linalg.LinAlgError, ValueError):
                continue
            e = np.linalg.norm(m.apply(S) - D, axis=1)
            inl = e < thresh_px
            ni, me = int(inl.sum()), float(np.median(e[inl])) if inl.any() else np.inf
            if ni > best_n or (ni == best_n and me < best_err):
                best, best_n, best_err = inl, ni, me
        if best.sum() < n_min:
            best = np.ones(len(S), bool)
    m = _fit_exact(S[best], D[best], kind, prior_linear)
    for _ in range(3):  # refine: re-select inliers with the refined model
        e = np.linalg.norm(m.apply(S) - D, axis=1)
        new = e < thresh_px
        if new.sum() < n_min or np.array_equal(new, best):
            break
        best = new
        m = _fit_exact(S[best], D[best], kind, prior_linear)
    mask = np.zeros(len(src), bool)
    mask[np.where(ok)[0][best]] = True
    return m, mask


def select_image_map(src, dst, frames=None, kinds=("similarity", "affine", "homography", "quadratic"),
                     n_blocks=5, thresh_px=6.0, tie_px=0.25, seed=0):
    """Choose the map kind by time-blocked cross-validation (fit on 4 blocks of frames, test on the held-out one).

    A more complex kind must beat the simpler one by more than `tie_px` of held-out median error to be chosen.
    Returns (ImageMap fitted on all data, report dict with per-kind held-out median errors).
    """
    src = np.asarray(src, float).reshape(-1, 2)
    dst = np.asarray(dst, float).reshape(-1, 2)
    t = np.arange(len(src)) if frames is None else np.asarray(frames)
    ok = np.isfinite(src).all(1) & np.isfinite(dst).all(1)
    order = np.argsort(t[ok], kind="stable")
    blocks = np.empty(ok.sum(), int)
    blocks[order] = np.arange(ok.sum()) * n_blocks // max(ok.sum(), 1)
    S, D = src[ok], dst[ok]
    cv = {}
    for k in kinds:
        errs = []
        for b in range(n_blocks):
            tr, te = blocks != b, blocks == b
            if tr.sum() < 3 * _MIN_PTS[k] or te.sum() == 0:
                continue
            try:
                m, _ = fit_image_map(S[tr], D[tr], k, thresh_px, seed=seed)
            except (np.linalg.LinAlgError, ValueError):
                continue
            errs.append(np.linalg.norm(m.apply(S[te]) - D[te], axis=1))
        cv[k] = float(np.median(np.concatenate(errs))) if errs else np.inf
    chosen = kinds[0]
    for k in kinds[1:]:
        if cv[k] < cv[chosen] - tie_px:
            chosen = k
    m, inl = fit_image_map(S, D, chosen, thresh_px, seed=seed)
    return m, {"cv_median_err_px": cv, "chosen": chosen, "inlier_frac": float(inl.mean()), "n": int(ok.sum())}


# ---------------------------------------------------------------------------------------------- residual offset
class OffsetTracker:
    """Time-varying residual offset c(t) such that dst(t) ~= map(src(t)) + c(t).

    Robust windowed median of the residuals of the last `window` frames (mode="causal": frames t-window..t-1, usable
    online) or of both sides excluding frame t (mode="centered", offline). After `min_count` residuals have been seen,
    a residual further than `gate_px` from the current estimate is treated as a mismatch (wrong detection) and
    ignored. Frames without an estimate get the last one (causal) or the static zero offset.
    """

    def __init__(self, window=5, mode="causal", gate_px=25.0, min_count=3, max_age=40):
        if mode not in ("causal", "centered"):
            raise ValueError("mode must be 'causal' or 'centered'")
        self.window, self.mode, self.gate_px, self.min_count, self.max_age = window, mode, gate_px, min_count, max_age

    def run(self, residuals):
        """residuals: (T,2) with NaN rows where no correspondence. Returns (offsets (T,2), n_used (T,), accepted (T,))."""
        r = np.asarray(residuals, float).reshape(-1, 2)
        T = len(r)
        have = np.isfinite(r).all(1)
        accepted = have.copy()
        # gating pass (causal, so that a wrong detection does not pull the estimate)
        est = np.zeros(2)
        hist = []
        last_t = -10 ** 9
        for t in range(T):
            if t - last_t > self.max_age:
                hist = []
            if have[t]:
                if len(hist) >= self.min_count and np.linalg.norm(r[t] - est) > self.gate_px:
                    accepted[t] = False
                else:
                    hist.append(r[t])
                    hist = hist[-self.window:]
                    est = np.median(hist, axis=0)
                    last_t = t
        rr = np.where(accepted[:, None], r, np.nan)
        out = np.zeros((T, 2))
        n_used = np.zeros(T, int)
        prev = np.zeros(2)
        for t in range(T):
            if self.mode == "causal":
                w = rr[max(0, t - self.window):t]
            else:
                w = np.concatenate([rr[max(0, t - self.window):t], rr[t + 1:t + 1 + self.window]])
            w = w[np.isfinite(w).all(1)]
            n_used[t] = len(w)
            if len(w) >= min(self.min_count, self.window):
                prev = np.median(w, axis=0)
                out[t] = prev
            else:
                out[t] = prev if self.mode == "causal" else 0.0
        return out, n_used, accepted


# --------------------------------------------------------------------------------------------- self-calibration
@dataclass
class CalibrationResult:
    map: ImageMap
    pairs_src: np.ndarray      # (T,2) matched src centres, NaN where unmatched
    pairs_dst: np.ndarray
    report: dict

    def residuals(self):
        return self.pairs_dst - self.map.apply(np.nan_to_num(self.pairs_src))


def _as_dets(d, min_score=-np.inf):
    """One frame's detections as a (k,5) array (x, y, w, h, score); score 1 if not given; filtered by score."""
    d = np.asarray(d, float)
    if d.size == 0:
        return np.zeros((0, 5))
    d = d.reshape(-1, d.shape[-1])
    if d.shape[1] == 4:
        d = np.column_stack([d, np.ones(len(d))])
    return d[d[:, 4] >= min_score]


def _best_per_frame(dets, min_score):
    """Centre (T,2) of the top-scoring detection per frame (NaN if none)."""
    out = np.full((len(dets), 2), np.nan)
    for t, d in enumerate(dets):
        d = _as_dets(d, min_score)
        if len(d):
            j = int(np.argmax(d[:, 4]))
            out[t] = d[j, :2] + d[j, 2:4] / 2
    return out


def self_calibrate(src_dets, dst_dets, kind="similarity", min_score=0.5, thresh_px=8.0, min_pairs=30,
                   min_spread_px=15.0, prior_linear=None, assoc_gate_px=20.0, seed=0):
    """Calibrate the src->dst image map WITHOUT labels, from each camera's own detections of the same target.

    src_dets / dst_dets: per-frame lists of detections (x, y, w, h[, score]) in each camera's pixels, same frame
    index = same time (run time alignment first if the clocks differ).
    1. take the top detection per frame in each camera, RANSAC-fit the map on frames where both exist;
    2. re-associate: in every frame, pick the dst detection closest to the mapped src detections (within
       `assoc_gate_px`), refit;
    3. if the target's spread in src is below `min_spread_px`, scale/rotation are not observable: fall back to
       translation with `prior_linear` (or refuse if no prior is given).
    report["status"]: "ok" | "translation_only" | "refused" (too few pairs / no prior).
    """
    T = len(src_dets)
    if len(dst_dets) != T:
        raise ValueError("src_dets and dst_dets must cover the same frames")
    a = _best_per_frame(src_dets, min_score)
    b = _best_per_frame(dst_dets, min_score)
    both = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    rep = {"n_pairs_initial": int(both.sum())}
    if both.sum() < min_pairs:
        rep["status"] = "refused"
        rep["reason"] = f"only {int(both.sum())} frames with a detection in both cameras (< {min_pairs})"
        return CalibrationResult(None, a, b, rep)
    spread = float(np.sqrt(np.trace(np.cov(a[both].T))))
    rep["src_spread_px"] = spread
    k = kind
    if spread < min_spread_px:
        if prior_linear is None:
            rep["status"] = "refused"
            rep["reason"] = f"target spread {spread:.1f} px < {min_spread_px}: scale not observable and no prior"
            return CalibrationResult(None, a, b, rep)
        k = "translation"
    m, inl = fit_image_map(a[both], b[both], k, thresh_px, prior_linear=prior_linear, seed=seed)
    # re-association with all detections
    pa, pb = np.full((T, 2), np.nan), np.full((T, 2), np.nan)
    for t in range(T):
        ds, dd = _as_dets(src_dets[t], min_score), _as_dets(dst_dets[t], min_score)
        if not len(ds) or not len(dd):
            continue
        cs, cd = ds[:, :2] + ds[:, 2:4] / 2, dd[:, :2] + dd[:, 2:4] / 2
        dist = np.linalg.norm(m.apply(cs)[:, None, :] - cd[None, :, :], axis=2)
        i, j = np.unravel_index(np.argmin(dist), dist.shape)
        if dist[i, j] <= assoc_gate_px:
            pa[t], pb[t] = cs[i], cd[j]
    both2 = np.isfinite(pa).all(1)
    if both2.sum() >= min_pairs:
        m, inl = fit_image_map(pa[both2], pb[both2], k, thresh_px, prior_linear=prior_linear, seed=seed)
    else:
        pa, pb = np.where(both[:, None], a, np.nan), np.where(both[:, None], b, np.nan)
    e = np.linalg.norm(m.apply(np.nan_to_num(pa)) - pb, axis=1)
    rep.update(status="ok" if k != "translation" else "translation_only", kind=k, n_pairs=int(np.isfinite(e).sum()),
               inlier_frac=float(inl.mean()), median_fit_err_px=float(np.nanmedian(e)), scale=m.scale)
    return CalibrationResult(m, pa, pb, rep)


# ------------------------------------------------------------------------------------------------------ metrics
def box_iou(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, 0], b[:, 0])
    y1 = np.maximum(a[:, 1], b[:, 1])
    x2 = np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2])
    y2 = np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum(a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter, 1e-12)


def transfer_metrics(m: ImageMap, src_boxes, dst_boxes, offsets=None):
    """Score a map on labelled pairs: centre error (dst px) and IoU of the transferred src box with the dst box."""
    sb = np.asarray(src_boxes, float).reshape(-1, 4)
    db = np.asarray(dst_boxes, float).reshape(-1, 4)
    ok = np.isfinite(sb).all(1) & np.isfinite(db).all(1)
    tb = m.apply_boxes(np.nan_to_num(sb))
    if offsets is not None:
        tb[:, :2] += np.asarray(offsets, float).reshape(-1, 2)
    ce = np.linalg.norm((tb[:, :2] + tb[:, 2:] / 2) - (db[:, :2] + db[:, 2:] / 2), axis=1)
    iou = box_iou(tb, np.nan_to_num(db))
    ce, iou = ce[ok], iou[ok]
    if not len(ce):
        return {"n": 0}
    return {"n": int(ok.sum()), "center_err_median_px": float(np.median(ce)),
            "center_err_p90_px": float(np.percentile(ce, 90)), "iou_median": float(np.median(iou)),
            "iou_ge_0.5": float(np.mean(iou >= 0.5))}
