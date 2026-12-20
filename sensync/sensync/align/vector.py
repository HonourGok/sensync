"""Multi-channel lag estimation: B(t) ~ M A(t-k) + c with M free (dB x dA), score = explained-variance share R^2(k) for every lag
by FFT. Sign-aware, so it does not accept the spurious peaks that |v|-based correlation accepts when two channels are
anti-correlated (measured: OctoSense IR dy vs gyro, Pearson gate accepted -761 ms; this method: spread 1.7 ms vs 38 ms over
windows). It needs both streams' DERIVATIVE VECTORS (see time._deriv_grid), no shared frame (M absorbs rotation and scale).
Its sigma is `fisher_sigma_vec` (same construction as the scalar one, summed over channels); the gate uses sqrt(R^2), the block spread and that sigma."""
from __future__ import annotations

import numpy as np

from scipy.signal import fftconvolve

from .xcorr import block_lags, finite_rows, min_overlap_samples, pack, refine, secondary_peak, two_pass, xc


def linear_map_curve(A, B):
    """R^2(k) of the best linear map from A(t-k) to B(t), for every lag. A (Na,dA), B (Nb,dB), NaN rows = invalid.
    Returns (ks, r2, n) with the same lag convention as masked_xcorr."""
    mA, mB = np.isfinite(A).all(1), np.isfinite(B).all(1)
    fA, fB = mA.astype(float), mB.astype(float)
    a = np.where(mA[:, None], A - A[mA].mean(0), 0.0)
    b = np.where(mB[:, None], B - B[mB].mean(0), 0.0)
    dA, dB = a.shape[1], b.shape[1]
    n = np.rint(xc(fA, fB))
    Sa = np.stack([xc(a[:, i], fB) for i in range(dA)], 1)
    Sb = np.stack([xc(fA, b[:, j]) for j in range(dB)], 1)
    K = len(n)
    Saa = np.empty((K, dA, dA)); Sab = np.empty((K, dA, dB)); Sbb = np.zeros(K)
    for i in range(dA):
        for i2 in range(i, dA):
            Saa[:, i, i2] = Saa[:, i2, i] = xc(a[:, i] * a[:, i2], fB)
        for j in range(dB):
            Sab[:, i, j] = xc(a[:, i], b[:, j])
    for j in range(dB):
        Sbb += xc(fA, b[:, j] ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        nn = np.maximum(n, 1)
        Caa = Saa - Sa[:, :, None] * Sa[:, None, :] / nn[:, None, None]
        Cab = Sab - Sa[:, :, None] * Sb[:, None, :] / nn[:, None, None]
        Cbb = Sbb - (Sb ** 2).sum(1) / nn
        Caa += 1e-9 * np.eye(dA) * (np.trace(Caa, axis1=1, axis2=2)[:, None, None] / dA + 1e-12)
        r2 = np.einsum("kij,kij->k", Cab, np.linalg.solve(Caa, Cab)) / Cbb
    r2[(n < 10) | ~np.isfinite(r2)] = np.nan
    return np.arange(-(len(A) - 1), len(B)), np.clip(r2, 0, 1), n


def fisher_sigma_vec(A, B, k, dt):
    """sigma (s) of the lag from the Gauss-Newton information of B(t) ~ M A(t-k) + c with M re-fitted at k: per channel j the residual
    variance v_j and the lag gradient (M dA/dt)_j give I = sum_t sum_j (M g)_j^2 / v_j; the residual's integral time scale (averaged
    over channels, as in time._fisher_sigma) turns the correlated samples into an effective count. inf if it cannot be computed."""
    k = int(round(k)); lo, hi = max(0, k), min(len(B), len(A) + k)
    if hi - lo < 50:
        return np.inf
    a, b = A[lo - k:hi - k], B[lo:hi]
    g = np.gradient(A, dt, axis=0)[lo - k:hi - k]
    m = finite_rows(a) & finite_rows(b) & finite_rows(g)
    if m.sum() < 50:
        return np.inf
    X = np.column_stack([a[m], np.ones(m.sum())])
    coef, *_ = np.linalg.lstsq(X, b[m], rcond=None)
    e = b[m] - X @ coef; v = e.var(axis=0)
    if not (v > 0).all():
        return np.inf
    Mg = g[m] @ coef[:-1]                                       # (n, dB): d(prediction)/d(lag), up to sign
    gm2 = float(np.mean(np.sum(Mg ** 2 / v, axis=1)))
    if gm2 <= 0:
        return np.inf
    e0 = (e - e.mean(axis=0)) / np.sqrt(v); nl = min(len(e0) - 1, int(1.0 / dt))
    ac = sum(fftconvolve(e0[:, j], e0[::-1, j], mode="full")[len(e0) - 1:len(e0) + nl] for j in range(e0.shape[1])) / (e0 ** 2).sum()
    zc = np.where(ac <= 0)[0]; upto = zc[0] if len(zc) else len(ac)
    tau_c = dt * (1.0 + 2.0 * ac[1:upto].sum())
    return float(np.sqrt(tau_c / (m.sum() * dt * gm2)))


def _vec_curve(A, Bb, min_n):
    ks, r2, n = linear_map_curve(A, Bb)
    r2 = np.where(n >= min_n, r2, np.nan)
    return ks, r2


def estimate_pair_vec(A, B, dt, min_overlap_frac=0.5, min_overlap_s=4.0, drift=True):
    """Same result keys as time.estimate_pair (peak_r = sqrt(R^2); sigma_s = fisher_sigma_vec)."""
    min_n = min_overlap_samples(A, B, dt, min_overlap_frac, min_overlap_s)
    once = lambda A_, B_: _once(A_, B_, dt, min_n, drift)
    return two_pass(once, _vec_curve, A, B, dt, min_n) if drift else once(A, B)


def _once(A, B, dt, min_n, drift):
    ks, r2, n = linear_map_curve(A, B)
    ok = np.isfinite(r2) & (n >= min_n)
    fin = np.where(ok)[0]
    if not len(fin):
        return None
    j = int(fin[np.argmax(r2[fin])])
    k = refine(ks, r2, j)
    tc, lags, _ = block_lags(A, B, int(round(k)), dt, curve=_vec_curve)
    r2f = np.where(ok, r2, np.nan)
    amb = float(np.sqrt(max(secondary_peak(ks, np.where(np.isfinite(r2f), r2f, -1), j, dt), 0)))
    return pack(k, dt, ks, np.sqrt(r2f), j, fin, n, lags, tc, None, fisher_sigma_vec(A, B, k, dt), amb, drift)
