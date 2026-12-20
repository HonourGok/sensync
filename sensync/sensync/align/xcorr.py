"""Lag estimation core shared by the |v|-Pearson estimator (time.py) and the multi-channel one (vector.py): masked FFT cross-correlation,
peak refinement, block-wise lags, linear drift fit, drift removal and the two-pass estimate, result packing, loop closure.
Nothing here knows about streams or stages."""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, find_peaks


def xc(x, y):
    """c[m] = sum_i x[i-k] y[i] for k = m-(len(x)-1), i.e. lags -(Lx-1) .. (Ly-1)."""
    return fftconvolve(y, x[::-1], mode="full")


def masked_xcorr(SA, SB, min_n):
    """Pearson r(k) of SB[i] vs SA[i-k] over the samples where both are finite, for every lag k.

    Returns (ks, r, n). r is NaN where the overlap has fewer than min_n samples or no variance.
    """
    mA, mB = np.isfinite(SA), np.isfinite(SB)
    a = np.where(mA, SA - np.nanmean(SA), 0.0)
    b = np.where(mB, SB - np.nanmean(SB), 0.0)
    fA, fB = mA.astype(float), mB.astype(float)
    n = np.rint(xc(fA, fB))
    Sa, Sb = xc(a, fB), xc(fA, b)
    Saa, Sbb, Sab = xc(a * a, fB), xc(fA, b * b), xc(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        va = Saa - Sa**2 / n
        vb = Sbb - Sb**2 / n
        r = (Sab - Sa * Sb / n) / np.sqrt(va * vb)
    bad = ~((n >= min_n) & (va > 1e-14 * n) & (vb > 1e-14 * n)) | ~np.isfinite(r)
    r = np.clip(r, -1.0, 1.0)
    r[bad] = np.nan
    return np.arange(-(len(SA) - 1), len(SB)), r, n


def refine(ks, r, j):
    delta = 0.0
    if 0 < j < len(r) - 1 and np.isfinite(r[j - 1 : j + 2]).all():
        den = r[j - 1] - 2 * r[j] + r[j + 1]
        if den < 0:
            delta = float(np.clip(0.5 * (r[j - 1] - r[j + 1]) / den, -1, 1))
    return ks[j] + delta


def secondary_peak(ks, r, j, dt, guard_s=0.3, min_prominence=0.05):
    rr = np.where(np.isfinite(r), r, -1.0)
    peaks, _ = find_peaks(rr, prominence=min_prominence)
    others = [rr[p] for p in peaks if abs(ks[p] - ks[j]) * dt > guard_s]
    return float(max(others)) if others else 0.0



def finite_rows(S):
    return np.isfinite(S) if S.ndim == 1 else np.isfinite(S).all(axis=1)


def min_overlap_samples(SA, SB, dt, min_overlap_frac, min_overlap_s):
    return max(int(min_overlap_s / dt), int(min_overlap_frac * min(finite_rows(SA).sum(), finite_rows(SB).sum())))


def pearson_curve(SA, SB, min_n):
    ks, r, _ = masked_xcorr(SA, SB, min_n)
    return ks, r


def block_lags(SA, SB, k0, dt, curve=pearson_curve, window_s=0.3, min_block_s=3.0):
    """Lag re-estimated on consecutive blocks of SB, each searched within +-window_s of the global lag k0 (samples).
    `curve(SA, SB_block, min_n) -> (ks, score)` is the lag-score function (Pearson r for |v| signals, R^2 for vectors).
    Returns (t_centre_s on SB's axis, lag_s, peak_score) arrays, one entry per block (NaN where a block has no usable peak); empty if
    SB is too short (8 blocks if >= 48 s, else 4 if >= 12 s; shorter blocks are too noisy for the gate)."""
    valid = np.where(finite_rows(SB))[0]
    span = (valid[-1] - valid[0]) * dt if len(valid) else 0.0
    n = 8 if span >= 16 * min_block_s else 4 if span >= 4 * min_block_s else 0
    if n == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    edges = np.linspace(valid[0], valid[-1], n + 1).astype(int)
    w = int(window_s / dt)
    tc, lags, sc = [], [], []
    for b in range(n):
        SBb = np.full_like(SB, np.nan)
        SBb[edges[b]:edges[b + 1]] = SB[edges[b]:edges[b + 1]]
        ks, r = curve(SA, SBb, int(min_block_s / dt * 0.5))
        sel = np.where((np.abs(ks - k0) <= w) & np.isfinite(r))[0]
        tc.append(0.5 * (edges[b] + edges[b + 1]) * dt)
        if len(sel):
            j = sel[np.argmax(r[sel])]
            lags.append(refine(ks, r, j) * dt); sc.append(float(r[j]))
        else:
            lags.append(np.nan); sc.append(np.nan)
    return np.array(tc), np.array(lags), np.array(sc)


def fit_drift(tc, lags, min_sigmas=3.0, min_effect_s=0.005, max_drift=2e-3, min_span_s=45.0):
    """Straight line lag(t) = c + drift * (t - mean t) through the block lags. drift is s/s (1e-6 = 1 ppm) = d(offset)/dt.
    It is APPLIED only if |drift| > min_sigmas * se, it moves the end points by > min_effect_s, |drift| <= max_drift (2000 ppm: real
    clocks are far below, a larger fit is a mis-estimate), the line explains the block lags (residual std <= 0.6 x raw std) and the
    blocks span >= 45 s (the drift's se falls as T^1.5; on 30 s recordings a model mismatch made a 4-sigma fake drift of +-1700 ppm in
    2 of 36 runs, so short recordings keep the constant-offset model)."""
    out = dict(drift=0.0, drift_se=float("nan"), drift_applied=False, t_ref_s=float("nan"), resid_std_s=float("nan"))
    span = (tc[-1] - tc[0]) * len(tc) / (len(tc) - 1) if len(tc) > 1 else 0.0       # time covered by the blocks
    ok = np.isfinite(lags); tc, lags = tc[ok], lags[ok]
    if len(tc) < 4 or np.ptp(tc) <= 0:
        return out
    x = tc - tc.mean(); b = float((x @ (lags - lags.mean())) / (x @ x)); res = lags - lags.mean() - b * x
    se = float(np.sqrt(res @ res / (len(tc) - 2) / (x @ x)))
    out.update(drift=b, drift_se=se, t_ref_s=float(tc.mean()), resid_std_s=float(res.std()))
    out["drift_applied"] = bool(abs(b) > min_sigmas * se and abs(b) * span / 2 > min_effect_s and abs(b) <= max_drift
                                and out["resid_std_s"] <= 0.6 * float(lags.std()) and span >= min_span_s)
    return out


def dedrift(S, drift, t_ref_s, dt):
    """Resample S (rows = samples on a dt grid) so that a clock drift `drift` (s/s) about t_ref_s disappears:
    S'(tau) = S(t) with tau = t (1 - drift) + drift t_ref. NaN where the source is NaN or outside."""
    n = len(S); t = (np.arange(n) * dt - drift * t_ref_s) / (1.0 - drift)
    x = t / dt; i0 = np.floor(x).astype(int); f = x - i0
    ok = (i0 >= 0) & (i0 < n - 1)
    i0c = np.clip(i0, 0, n - 2)
    w = f if S.ndim == 1 else f[:, None]
    out = (1 - w) * S[i0c] + w * S[i0c + 1]
    bad = ~ok | ~(finite_rows(S)[i0c] & finite_rows(S)[i0c + 1])
    out[bad] = np.nan
    return out


def two_pass(once, curve, SA, SB, dt, min_n):
    """Run `once(SA, SB)`; if it found a significant drift, polish the drift on a 9-point grid around the block-fit value by maximising
    the correlation peak (the block fit has se ~100-250 ppm, the correlation uses all samples; measured median end error 8.4 ms single
    pass, 6.9 ms second pass without the grid, 4.7 ms with it), remove it from SB and estimate again, so the offset is the sharp one at
    the drift's reference time. Falls back to the first pass if removing the drift makes the match worse."""
    e = once(SA, SB)
    if e is None or not e["drift_applied"]:
        return e
    half = max(3 * e["drift_se"], 2e-4)
    grid = e["drift"] + np.linspace(-half, half, 9)
    peak = lambda d: np.nanmax(curve(SA, dedrift(SB, d, e["drift_t_ref_s"], dt), min_n)[1])
    d = float(np.clip(grid[int(np.nanargmax([peak(g) for g in grid]))], -2e-3, 2e-3))
    e2 = once(SA, dedrift(SB, d, e["drift_t_ref_s"], dt))
    if e2 is None or e2["peak_r"] < e["peak_r"]:
        return e
    e2.update(drift=d, drift_se=e["drift_se"], drift_applied=True, drift_t_ref_s=e["drift_t_ref_s"], block_std_s=e["block_std_s"])
    return e2


def pack(k, dt, ks, r, j, fin, n, lags, tc, strict, sigma_s, ambiguity_r, allow_drift=True):
    """Result dict shared by the |v|-Pearson and the vector estimator. block_std_s is the spread of the block lags, or, when a
    significant drift is found (and allowed), the spread around the fitted line (the drift explains the rest)."""
    d = fit_drift(tc, lags) if allow_drift else dict(drift=0.0, drift_se=float("nan"), drift_applied=False, t_ref_s=float("nan"), resid_std_s=float("nan"))
    fl = lags[np.isfinite(lags)]
    std = d["resid_std_s"] if d["drift_applied"] else float(np.std(fl)) if len(fl) >= 3 else float("nan")
    return dict(strict=strict, lag_s=float(k * dt), peak_r=float(r[j]), ambiguity_r=ambiguity_r,
                at_boundary=bool(j - fin[0] < 3 or fin[-1] - j < 3), overlap_s=float(n[j] * dt), sigma_s=sigma_s, block_std_s=std,
                drift=d["drift"], drift_se=d["drift_se"], drift_applied=d["drift_applied"], drift_t_ref_s=d["t_ref_s"], k=k, ks=ks, r=r)


def loop_closure(offset_b, sigma_b, d_bc, sigma_bc, offset_c, sigma_c):
    """Closure residual of the triangle reference A, B, C with offset_X = clock_X - clock_A and d_bc = clock_C - clock_B estimated directly
    from the B-C pair: r = offset_b + d_bc - offset_c (0 for consistent clocks), z = r / sqrt(sum of the three variances).
    Needs no ground truth, so it is the one consistency check that works on real recordings."""
    r = offset_b + d_bc - offset_c
    sr = float(np.sqrt(sigma_b ** 2 + sigma_bc ** 2 + sigma_c ** 2))
    return float(r), float(r / sr) if sr > 0 else float("inf")

