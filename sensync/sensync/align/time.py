"""Extrinsic-free temporal alignment from the target's own motion.

Observable: angular speed of the sensor->target line of sight, |d(los)/dt| (invariant to sensor
orientation and modality to first order, when sensors sit close together relative to target range).
The lag maximising the masked Pearson correlation of two such signals is the relative time offset.

Design choices (each one answers a measured failure of the first version, see bench/):
  * every stream lives on its *own* relative time axis (t - first sample). Clock epochs therefore do
    not matter: offsets of seconds or hours are found as long as the recordings cover the same event
    and overlap by `min_overlap_frac`.
  * the lag curve is computed for ALL lags by masked FFT cross-correlation (no hand-picked +-0.5 s window).
  * a peak sitting at the edge of the searchable lag range is reported as unreliable, never as success.
  * several uncertainty indicators are computed and reported; the `status` gate is set from measurements.

Limits (stated, not hidden):
  * only *relative* offsets are observable; the reference stream defines t=0
  * a target without enough angular manoeuvre gives an unobservable offset; the gate must say so
  * assumes baseline << range and (approximately) known intrinsics; gimbal-tracked sensors break it
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.signal import fftconvolve

from ..registry import DRIVERS, STAGES
from ..schema import ClockModel, Recording, TrackStream
from .xcorr import (block_lags, finite_rows, loop_closure, masked_xcorr, min_overlap_samples, pack, pearson_curve, refine,
                    secondary_peak, two_pass, xc)  # noqa: F401  (xc, masked_xcorr re-exported)


@dataclass
class PairEstimate:
    stream_id: str
    reference_id: str
    offset_s: float  # recorded_stream - recorded_reference at t_ref_s (plus drift_ppm * elapsed time if drift_applied)
    t_ref_s: float  # seconds since recording start (min first timestamp), on the reference clock
    peak_r: float  # masked Pearson r at the peak
    ambiguity_r: float  # r of the strongest separate secondary peak (0 if none)
    block_std_s: float  # spread of the offset estimated on 4-8 sub-blocks near the global peak (around the drift line if drift_applied)
    sigma_s: float  # Fisher/CRLB-style standard deviation estimate of the offset
    overlap_s: float  # seconds of overlapping valid signal at the peak
    at_boundary: bool  # peak sits at the edge of the searchable lag range
    status: str  # 'ok' | 'weak'
    notes: str = ""
    drift_ppm: float = 0.0  # fitted slope of the block lags (s/s * 1e6); only applied if drift_applied
    drift_se_ppm: float = float("nan")
    drift_applied: bool = False


# ----------------------------------------------------------------------------- signals
def _bin_mean(t, dirs, bin_s):
    b = np.floor((t - t[0]) / bin_s).astype(np.int64)
    _, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, weights=t) / cnt
    db = np.stack([np.bincount(inv, weights=dirs[:, k]) / cnt for k in range(3)], axis=1)
    return tb, db


def _deriv_grid(stream: TrackStream, dt: float, smooth_hz=None, signal="angular", max_gap_s=0.5, max_rate_hz=200.0):
    """Derivative of the stream's direction (or xyz, signal='linear') per component, on its own uniform relative grid
    arange(0, T, dt). Returns (D (N,3), t_first_ns) with NaN rows where undefined (outside coverage, gaps > max_gap_s), or None.
    Samples sharing a timestamp are averaged (not dropped). smooth_hz: fixed common smoothing bandwidth for every sensor
    (None = per-signal GCV)."""
    if signal == "linear":
        if "xyz" not in stream.data:
            return None
        dirs = stream.data["xyz"]
    else:
        dirs = DRIVERS[stream.driver]().los(stream)
    ok = np.isfinite(dirs).all(axis=1)
    tn, dirs = stream.t_ns[ok], dirs[ok]
    if len(tn) < 30:
        return None
    t0 = int(tn[0])
    u, inv, cnt = np.unique(tn, return_inverse=True, return_counts=True)
    if len(u) != len(tn):
        dirs = np.stack([np.bincount(inv, weights=dirs[:, k]) / cnt for k in range(3)], axis=1)
        tn = u
    t = (tn - t0) / 1e9
    if len(t) > 30 and np.median(np.diff(t)) < 1.0 / max_rate_hz:
        t, dirs = _bin_mean(t, dirs, 1.0 / max_rate_hz)
    if len(t) < 30:
        return None
    lam = None if smooth_hz is None else float(np.median(np.diff(t))) / (2 * np.pi * smooth_hz) ** 4
    grid = np.arange(0.0, t[-1], dt)
    D = np.stack([make_smoothing_spline(t, dirs[:, k], lam=lam).derivative()(grid) for k in range(3)], axis=1)
    idx = np.searchsorted(t, grid)
    valid = (idx > 0) & (idx < len(t))
    gap = np.full(grid.shape, np.inf)
    gap[valid] = t[idx[valid]] - t[idx[valid] - 1]
    D[~valid | (gap > max_gap_s)] = np.nan
    return D, t0


def speed_signal(stream: TrackStream, dt: float, smooth_hz=None, signal="angular"):
    """Scalar speed: line-of-sight angular speed (rad/s) or, signal='linear', the 3D speed (m/s) of data['xyz'] (invariant to
    the frame the positions are given in). Returns (signal, t_first_ns) or None."""
    r = _deriv_grid(stream, dt, smooth_hz, signal=signal)
    return None if r is None else (np.sqrt((r[0] ** 2).sum(axis=1)), r[1])


# ----------------------------------------------------------------------------- correlation
def _fisher_sigma(SA, SB, k, dt):
    """sigma of the lag from the Gauss-Newton information of b ~ alpha*a(t-k)+beta, with the residual's
    integral time scale used as the correlation length (the signals are smooth, samples are not independent)."""
    k = int(round(k))
    lo, hi = max(0, k), min(len(SB), len(SA) + k)
    if hi - lo < 50:
        return np.inf
    a, b = SA[lo - k : hi - k], SB[lo:hi]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 50:
        return np.inf
    g = np.gradient(SA, dt)[lo - k : hi - k]
    m &= np.isfinite(g)
    A = np.stack([a[m], np.ones(m.sum())], axis=1)
    coef, *_ = np.linalg.lstsq(A, b[m], rcond=None)
    e = b[m] - A @ coef
    var_e = float(e.var())
    gm2 = float(np.mean((coef[0] * g[m]) ** 2))
    if gm2 <= 0 or var_e <= 0:
        return np.inf
    e0 = e - e.mean()
    nl = min(len(e0) - 1, int(1.0 / dt))
    ac = fftconvolve(e0, e0[::-1], mode="full")[len(e0) - 1 : len(e0) + nl] / (e0 @ e0)
    zc = np.where(ac <= 0)[0]
    upto = zc[0] if len(zc) else len(ac)
    tau_c = dt * (1.0 + 2.0 * ac[1:upto].sum())
    T = m.sum() * dt
    return float(np.sqrt(var_e * tau_c / (T * gm2)))


def strict_checks(SA, SB, ks, r, j, dt, search_s=3.0, tol_s=0.05, min_agree=None):
    """Extra false-accept guards (opt-in). (1) two-sided: an anti-correlated channel pair produces a strong NEGATIVE peak; if the
    most negative correlation is as strong as the chosen positive peak the pair is rejected. (2) free block consensus: each block of SB
    is cross-correlated on its own over +-search_s around the global lag; at least 3/4 (6/8) of the blocks must peak within
    `tol_s` of the global lag. Returns dict(neg_r, anti, block_lags_s, block_r, agree, ok)."""
    fin = np.isfinite(r)
    neg = float(np.min(r[fin])) if fin.any() else 0.0
    anti = bool(-neg >= 0.9 * r[j])
    _, lags, rs = block_lags(SA, SB, int(round(ks[j])), dt, window_s=search_s)
    k_s = float(ks[j] * dt)
    agree = int(np.nansum(np.abs(lags - k_s) <= tol_s))
    need = min_agree if min_agree is not None else int(np.ceil(0.75 * len(lags)))
    return dict(neg_r=neg, anti=anti, block_lags_s=list(lags), block_r=list(rs), agree=agree, ok=bool((not anti) and agree >= need))


def estimate_pair(SA, SB, dt, min_overlap_frac=0.5, min_overlap_s=4.0, strict=False, drift=True):
    """Lag k (samples) with SB[i] ~ SA[i-k] over the valid-overlap lag range, plus quality indicators. drift=False: constant-offset
    model only (no drift fit, no second pass)."""
    min_n = min_overlap_samples(SA, SB, dt, min_overlap_frac, min_overlap_s)
    once = lambda A, B: _estimate_once(A, B, dt, min_n, strict, drift)
    return two_pass(once, pearson_curve, SA, SB, dt, min_n) if drift else once(SA, SB)


def _estimate_once(SA, SB, dt, min_n, strict, drift):
    ks, r, n = masked_xcorr(SA, SB, min_n)
    fin = np.where(np.isfinite(r))[0]
    if len(fin) == 0:
        return None
    j = int(fin[np.argmax(r[fin])])
    k = refine(ks, r, j)
    st = strict_checks(SA, SB, ks, r, j, dt) if strict else None
    tc, lags, _ = block_lags(SA, SB, int(round(k)), dt)
    return pack(k, dt, ks, r, j, fin, n, lags, tc, st, _fisher_sigma(SA, SB, k, dt), secondary_peak(ks, r, j, dt), drift)


@STAGES.register("time_align")
class TimeAlignStage:
    """Estimate each stream's time offset (and, when significant, a linear drift) relative to a reference stream."""

    def __init__(self, reference=None, dt=1e-3, smooth_hz=None, min_overlap_frac=0.5, min_overlap_s=4.0,
                 max_offset_s=None, min_peak_r=0.5, max_block_std_s=0.05, max_sigma_s=0.03, signal="angular", strict=False, method="pearson", estimate_drift=True, closure=False, closure_z=3.0):
        self.closure, self.closure_z = closure, closure_z  # closure: also estimate every pair of non-reference streams and check the triangles
        self.estimate_drift = estimate_drift  # apply a linear clock drift when the block lags show a significant one (see fit_drift)
        if method not in ("pearson", "linear_map"):
            raise ValueError(f"method must be 'pearson' or 'linear_map', got {method!r}")
        if method == "linear_map" and strict:
            raise ValueError("strict=True is only implemented for method='pearson'")
        self.method = method  # "pearson": |v| masked Pearson (default); "linear_map": multi-channel R^2 (align/vector.py), sign-aware
        self.strict = strict  # opt-in: also require no anti-correlated peak and free block consensus (see strict_checks)
        self.signal = signal  # 'angular': LOS angular speed (cameras, radar, no shared frame needed); 'linear': 3D speed of xyz (metric streams)
        self.reference = reference
        self.dt = dt
        self.smooth_hz = smooth_hz
        self.min_overlap_frac = min_overlap_frac
        self.min_overlap_s = min_overlap_s
        self.max_offset_s = max_offset_s  # optional plausibility check: an estimate with |offset| above it is
        #                                   reported 'weak' (it does NOT narrow the search); None = off
        self.min_peak_r = min_peak_r
        # Gate thresholds were chosen on 96 benchmark runs (bench/analyze_gate.py) and validated on 144 unseen
        # runs. peak_r and the secondary-peak ratio were measured to NOT separate right from wrong offsets
        # (wrong runs reach peak_r=0.999); the Fisher sigma does. None disables a threshold.
        self.max_block_std_s = max_block_std_s
        self.max_sigma_s = max_sigma_s

    def _status(self, est):
        why = []
        if est["at_boundary"]:
            why.append("peak at the edge of the searchable lag range")
        if est["peak_r"] < self.min_peak_r:
            why.append(f"peak_r {est['peak_r']:.2f} < {self.min_peak_r}")
        if self.max_block_std_s is not None and not est["block_std_s"] <= self.max_block_std_s:
            why.append(f"block_std {est['block_std_s'] * 1e3:.0f} ms > {self.max_block_std_s * 1e3:.0f} ms")
        if self.max_sigma_s is not None and not np.isnan(est["sigma_s"]) and not est["sigma_s"] <= self.max_sigma_s:
            why.append(f"sigma {est['sigma_s'] * 1e3:.0f} ms > {self.max_sigma_s * 1e3:.0f} ms")
        st = est.get("strict")
        if st is not None and not st["ok"]:
            why.append("anti-correlated channels" if st["anti"] else f"block consensus {st['agree']}/{len(st['block_lags_s'])} within 50 ms")
        return ("weak", "; ".join(why)) if why else ("ok", "")

    def _estimate(self, SA, SB):
        if self.method == "linear_map":
            from .vector import estimate_pair_vec
            return estimate_pair_vec(SA, SB, self.dt, self.min_overlap_frac, self.min_overlap_s, drift=self.estimate_drift)
        return estimate_pair(SA, SB, self.dt, self.min_overlap_frac, self.min_overlap_s, strict=self.strict, drift=self.estimate_drift)

    def _closure(self, rec, ref, sig):
        """Triangles (ref, B, C) of streams that passed the gate: |z| > closure_z demotes the stream with the larger sigma to 'weak'."""
        ok = [sid for sid, s in rec.streams.items() if sid != ref and s.clock.status == "ok" and sig.get(sid) is not None]
        for i, b in enumerate(ok):
            for c in ok[i + 1:]:
                if rec.streams[b].clock.status != "ok" or rec.streams[c].clock.status != "ok":
                    continue
                (SB, b0), (SC, c0) = sig[b], sig[c]
                e = self._estimate(SB, SC)
                if e is None:
                    continue
                eb, ec = rec.streams[b].meta["time_estimate"], rec.streams[c].meta["time_estimate"]
                d_bc = (c0 - b0) / 1e9 + e["lag_s"]
                sg = [x if np.isfinite(x) else max(y, 1e-3) for x, y in ((eb.sigma_s, eb.block_std_s), (ec.sigma_s, ec.block_std_s), (e["sigma_s"], e["block_std_s"]))]
                r, z = loop_closure(eb.offset_s, sg[0], d_bc, sg[2], ec.offset_s, sg[1])
                row = {"stage": "time_align_closure", "reference": ref, "b": b, "c": c, "residual_s": r, "z": z}
                rec.report.append(row)
                if abs(z) > self.closure_z:
                    bad = b if sg[0] >= sg[1] else c
                    est = rec.streams[bad].meta["time_estimate"]
                    est.status, est.notes = "weak", (est.notes + "; " if est.notes else "") + f"loop closure {b}/{c}: z={z:.1f}"
                    rec.streams[bad].clock = ClockModel(est.offset_s, "weak")
                    for row in rec.report:   # the report row written earlier must say the same as the clock
                        if row.get("stage") == "time_align" and row.get("stream_id") == bad:
                            row["status"], row["notes"] = est.status, est.notes
                    rec.warnings.append(f"time_align: closure residual {r * 1e3:.0f} ms (z={z:.1f}) on {ref}/{b}/{c}; '{bad}' demoted to weak")

    def run(self, rec: Recording) -> Recording:
        if len(rec.streams) < 2:
            rec.warnings.append("time_align: need at least two streams")
            return rec
        ref = self.reference or rec.reference or next(iter(rec.streams))
        rec.reference = ref
        t0 = rec.t0_ns
        sig = {}
        todo = [sid for sid, s in rec.streams.items() if sid == ref or s.clock.status != "given"]
        if rec.streams[ref].clock.status != "given":
            rec.streams[ref].clock = ClockModel(0.0, "reference")
        if todo == [ref]:
            return rec
        for sid, s in rec.streams.items():
            if sid not in todo:
                sig[sid] = None
            elif isinstance(s, TrackStream):
                sig[sid] = (speed_signal(s, self.dt, self.smooth_hz, signal=self.signal) if self.method == "pearson"
                            else _deriv_grid(s, self.dt, self.smooth_hz, signal=self.signal))
            else:
                sig[sid] = None
                if sid != ref:
                    rec.warnings.append(f"time_align: '{sid}' is a '{s.kind}' stream; needs a target track "
                                        "(e.g. from a detector); left uncorrected")
        if sig[ref] is None:
            rec.warnings.append(f"time_align: reference '{ref}' has too few usable samples")
            return rec
        SA, a0 = sig[ref]
        for sid, s in rec.streams.items():
            if sid == ref:
                continue
            if s.clock.status == "given":
                continue  # an offset stated in the manifest (or by an earlier run) is never re-estimated
            if sig[sid] is None:
                if isinstance(s, TrackStream):
                    rec.warnings.append(f"time_align: '{sid}' has too few usable samples; left uncorrected")
                continue
            SB, b0 = sig[sid]
            e = self._estimate(SA, SB)
            if e is None:
                rec.warnings.append(f"time_align: '{sid}' and '{ref}' do not overlap enough; left uncorrected")
                continue
            # lag is on the relative axes; offset in recorded clocks: d = (b0 - a0) + lag
            offset = (b0 - a0) / 1e9 + e["lag_s"]
            offset_implausible = self.max_offset_s is not None and abs(offset) > self.max_offset_s
            lo_rel = max(0.0, -e["lag_s"])
            hi_rel = min(len(SA) * self.dt, len(SB) * self.dt - e["lag_s"])
            t_ref = (a0 - t0) / 1e9 + (lo_rel + hi_rel) / 2.0
            status, why = self._status(e)
            if offset_implausible:
                status, why = "weak", (why + "; " if why else "") + f"|offset| {abs(offset):.2f} s > max_offset_s"
            est = PairEstimate(
                stream_id=sid, reference_id=ref, offset_s=float(offset), t_ref_s=float(t_ref),
                peak_r=e["peak_r"], ambiguity_r=e["ambiguity_r"], block_std_s=e["block_std_s"],
                sigma_s=e["sigma_s"], overlap_s=e["overlap_s"], at_boundary=e["at_boundary"],
                status=status, notes=why, drift_ppm=e["drift"] * 1e6, drift_se_ppm=e["drift_se"] * 1e6, drift_applied=e["drift_applied"],
            )
            s.meta["time_estimate"] = est
            use_drift = status == "ok" and e["drift_applied"]
            s.clock = ClockModel(float(offset), status, e["drift"] if use_drift else 0.0, int(b0 + e["drift_t_ref_s"] * 1e9) if use_drift else 0)
            if status != "ok":
                rec.warnings.append(f"time_align: '{sid}' offset not reliable ({why}); left uncorrected")
            rec.report.append({"stage": "time_align", **asdict(est)})
        if self.closure:
            self._closure(rec, ref, sig)
        return rec
