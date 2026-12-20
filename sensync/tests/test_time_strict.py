"""Null-hypothesis tests for the opt-in strict time gate (strict_checks): real pair accepted, unrelated/anti-correlated/shuffled pairs rejected."""
import numpy as np
from sensync.align.time import estimate_pair

DT = 0.01

def _sig(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    k = np.exp(-np.arange(-60, 61) ** 2 / (2 * 15.0 ** 2))
    return np.convolve(x, k / k.sum(), "same")

def _ok(SA, SB):
    e = estimate_pair(SA, SB, DT, strict=True)
    # same acceptance as TimeAlignStage(strict=True): strict checks AND the stage's min_peak_r = 0.5
    return e is not None and e["strict"]["ok"] and e["peak_r"] >= 0.5, e

def test_true_pair_is_accepted_and_lag_recovered():
    A = _sig(6000, 1); lag = 37
    B = np.roll(A, lag) + 0.05 * np.random.default_rng(2).standard_normal(len(A))
    ok, e = _ok(A, B)
    assert ok and abs(e["lag_s"] - lag * DT) < 0.01

def test_anti_correlated_pair_is_rejected():
    A = _sig(6000, 3); B = -np.roll(A, 25)
    ok, e = _ok(A, B)
    assert not ok

def test_time_reversed_and_independent_signals_are_rejected():
    rej = tot = 0
    for seed in range(30):
        A = _sig(6000, 100 + seed)
        for B in (A[::-1].copy(), _sig(6000, 500 + seed)):
            tot += 1; rej += not _ok(A, B)[0]
    assert rej / tot >= 0.97   # false accept < 3%

def test_half_swapped_pair_is_rejected():
    rej = 0
    for seed in range(30):
        A = _sig(6000, 900 + seed); B = np.roll(A, 20)
        B = np.concatenate([B[3000:], B[:3000]])   # halves swapped: only half the data agrees with any single lag
        rej += not _ok(A, B)[0]
    assert rej >= 29


def test_strict_accepts_true_lags_far_from_zero():
    A = _sig(9000, 11)
    for lag in (400, 800):      # 4 s and 8 s: streams starting at different times
        B = np.roll(A, lag) + 0.05 * np.random.default_rng(2).standard_normal(len(A)); B[:lag] = np.nan
        ok, e = _ok(A, B)
        assert ok and abs(e["lag_s"] - lag * DT) < 0.02, lag


def test_stage_rejects_unknown_method_and_strict_with_linear_map():
    import pytest
    from sensync import TimeAlignStage
    with pytest.raises(ValueError):
        TimeAlignStage(method="linear-map")
    with pytest.raises(ValueError):
        TimeAlignStage(method="linear_map", strict=True)


def test_infinite_sigma_is_not_ok():
    from sensync import TimeAlignStage
    est = dict(at_boundary=False, peak_r=0.9, block_std_s=0.001, sigma_s=float("inf"), strict=None)
    assert TimeAlignStage()._status(est)[0] == "weak"
    est["sigma_s"] = float("nan")   # method without a sigma (linear_map): skipped, not failed
    assert TimeAlignStage()._status(est)[0] == "ok"
