"""Smoothing of a 2D point track with a constant-acceleration Kalman filter + RTS smoother.

Works on irregular timestamps, several sensors at once (each measurement has its own sigma) and long gaps.
The process noise `q` (white jerk, px^2/s^5) is not guessed: it is chosen by maximum likelihood of the
filter innovations over a log grid, so the same code adapts to a hover and to a hard manoeuvre.
The posterior std at a query time is the tracker's own statement of how much a filled label can be trusted;
bench/track_gap.py measures whether that statement is calibrated.
"""
from __future__ import annotations

import numpy as np


def _fq(dt, q):
    F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    Q = q * np.array([[dt**5 / 20, dt**4 / 8, dt**3 / 6], [dt**4 / 8, dt**3 / 3, dt**2 / 2], [dt**3 / 6, dt**2 / 2, dt]])
    return F, Q


def _merge(t, z, sig, bin_s):
    """One inverse-variance-weighted measurement per time bin (bin_s) so the filter never sees >1/bin_s Hz."""
    k = np.round(t / bin_s).astype(np.int64)
    u, inv = np.unique(k, return_inverse=True)
    w = 1.0 / sig**2
    sw = np.bincount(inv, w)
    tm = np.bincount(inv, w * t) / sw
    zm = np.column_stack([np.bincount(inv, w * z[:, a]) / sw for a in range(z.shape[1])])
    return tm, zm, 1.0 / np.sqrt(sw)


def _filter(tg, zg, sg, has, q, v0_var=1e5, a0_var=1e6, gate_d2=25.0):
    n = len(tg)
    # start at the first measurement with a (nearly) flat prior: a zero-pixel start with a tiny variance made the
    # first seconds of every track a confident wrong answer (found by review, bench now reports max error)
    x = np.zeros((3, 2))
    x[0] = zg[np.argmax(has)]
    P = np.diag([1e8, v0_var, a0_var])
    xs_f = np.empty((n, 3, 2)); Ps_f = np.empty((n, 3, 3)); xs_p = np.empty((n, 3, 2)); Ps_p = np.empty((n, 3, 3))
    Fs = np.empty((n, 3, 3))
    ll = 0.0
    n_acc, consec = 0, 0
    for i in range(n):
        if i == 0:
            F = np.eye(3); xp, Pp = x, P
        else:
            F, Q = _fq(tg[i] - tg[i - 1], q)
            xp, Pp = F @ x, F @ P @ F.T + Q
        Fs[i] = F
        xs_p[i], Ps_p[i] = xp, Pp
        if has[i]:
            S = Pp[0, 0] + sg[i] ** 2
            K = Pp[:, 0] / S
            nu = zg[i] - xp[0]
            d2 = float(np.sum(nu**2) / S)
            if n_acc >= 5 and consec < 3 and d2 > gate_d2:
                consec += 1
                # innovation far outside what this q predicts: treat as clutter (not used, capped likelihood cost),
                # otherwise the ML search would pick a huge q just to chase one bad point
                x, P = xp, Pp
                ll += -0.5 * (gate_d2 + 2 * np.log(2 * np.pi * S))
                xs_f[i], Ps_f[i] = x, P
                continue
            n_acc += 1
            consec = 0
            x = xp + np.outer(K, nu)
            P = Pp - np.outer(K, Pp[0])
            P = 0.5 * (P + P.T)
            ll += -0.5 * (d2 + 2 * np.log(2 * np.pi * S))
        else:
            x, P = xp, Pp
        xs_f[i], Ps_f[i] = x, P
    return xs_f, Ps_f, xs_p, Ps_p, Fs, ll


def _rts(xs_f, Ps_f, xs_p, Ps_p, Fs):
    n = len(xs_f)
    xs = xs_f.copy(); Ps = Ps_f.copy()
    for i in range(n - 2, -1, -1):
        C = Ps_f[i] @ Fs[i + 1].T @ np.linalg.inv(Ps_p[i + 1])
        xs[i] = xs_f[i] + C @ (xs[i + 1] - xs_p[i + 1])
        Ps[i] = Ps_f[i] + C @ (Ps[i + 1] - Ps_p[i + 1]) @ C.T
    return xs, Ps


def smooth_track(t_s, z, sigma, t_query_s, q=None, q_grid=None, bin_s=0.005, robust_iters=2, gate_sigma=4.0):
    """Smoothed 2D position at t_query_s.

    t_s (N,), z (N,2) measurements, sigma (N,) 1-sigma px per measurement (per-sensor). Returns dict with
    mean (Q,2), std (Q,) posterior position std (px, per axis), vel (Q,2), q (chosen), ll, n_used.
    Measurements farther than gate_sigma*their predicted std from the smoothed track are down-weighted
    (robust_iters rounds), so a clutter detection does not drag the track.
    """
    t_s = np.asarray(t_s, float); z = np.asarray(z, float); sigma = np.broadcast_to(np.asarray(sigma, float), t_s.shape).copy()
    t_query_s = np.asarray(t_query_s, float)
    ok = np.isfinite(t_s) & np.isfinite(z).all(axis=1) & np.isfinite(sigma)
    t_s, z, sigma = t_s[ok], z[ok], sigma[ok]
    if len(t_s) < 3:
        raise ValueError("need >= 3 measurements to smooth a track")
    t0 = t_s.min()
    t_s, tq = t_s - t0, t_query_s - t0
    w = np.ones(len(t_s))
    out = None
    for it in range(robust_iters + 1):
        tm, zm, sm = _merge(t_s, z, sigma / np.sqrt(w), bin_s)
        grid = np.unique(np.concatenate([tm, tq]))
        has = np.isin(grid, tm)
        zg = np.zeros((len(grid), 2)); sg = np.ones(len(grid))
        pos = np.searchsorted(grid, tm)
        zg[pos], sg[pos] = zm, sm
        qs = [q] if q is not None else (q_grid if q_grid is not None else 10.0 ** np.arange(-1, 9, 1.5))
        best = None
        for qq in qs:
            res = _filter(grid, zg, sg, has, qq)
            if best is None or res[5] > best[0][5]:
                best = (res, qq)
        (xs_f, Ps_f, xs_p, Ps_p, Fs, ll), qq = best
        xs, Ps = _rts(xs_f, Ps_f, xs_p, Ps_p, Fs)
        gi = np.clip(np.searchsorted(grid, t_s), 1, len(grid) - 1)
        gi = np.where(np.abs(grid[gi] - t_s) < np.abs(grid[gi - 1] - t_s), gi, gi - 1)  # nearest grid node
        resid = np.linalg.norm(z - xs[gi, 0], axis=1)
        pred_sd = np.sqrt(sigma**2 + Ps[gi, 0, 0])
        w = np.where(resid > gate_sigma * pred_sd * np.sqrt(2), (gate_sigma * pred_sd * np.sqrt(2) / np.maximum(resid, 1e-9)) ** 2, 1.0)
        out = (grid, xs, Ps, qq, ll)
    grid, xs, Ps, qq, ll = out
    qi = np.searchsorted(grid, tq)
    return {"mean": xs[qi, 0].copy(), "vel": xs[qi, 1].copy(), "std": np.sqrt(np.maximum(Ps[qi, 0, 0], 0.0)),
            "q": qq, "ll": ll, "n_used": int((w > 0.5).sum())}
