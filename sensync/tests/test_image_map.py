"""Image-plane alignment (align/image_map.py): known maps must be recovered, outliers rejected, degenerate cases
refused rather than guessed, and model selection must not overfit."""
import numpy as np
import pytest

from sensync.align.image_map import (ImageMap, OffsetTracker, _fit_exact, box_iou, fit_image_map,
                                     select_image_map, self_calibrate, transfer_metrics)


def _sim(s=0.37, deg=-0.5, t=(-30.0, 95.0)):
    a = np.radians(deg)
    M = np.eye(3)
    M[:2, :2] = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    M[:2, 2] = t
    return ImageMap("similarity", M)


def _pts(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(100, 1800, n), rng.uniform(100, 1000, n)])


@pytest.mark.parametrize("kind", ["similarity", "affine", "homography", "quadratic"])
def test_exact_fit_recovers_its_own_kind(kind):
    src = _pts()
    if kind == "homography":
        H = np.array([[0.36, 0.01, -20], [-0.005, 0.38, 90], [2e-6, 1e-6, 1.0]])
        true = ImageMap("homography", H)
    elif kind == "quadratic":
        true = _fit_exact(src, _sim().apply(src) + 1e-5 * (src - 900) ** 2, "quadratic")
    elif kind == "affine":
        A = np.array([[0.35, 0.02, -25], [0.01, 0.40, 88], [0, 0, 1.0]])
        true = ImageMap("affine", A)
    else:
        true = _sim()
    dst = true.apply(src)
    m, inl = fit_image_map(src, dst, kind, thresh_px=1.0)
    assert inl.all()
    assert np.max(np.linalg.norm(m.apply(src) - dst, axis=1)) < 1e-6


def test_ransac_rejects_30_percent_gross_outliers():
    rng = np.random.default_rng(1)
    src = _pts(500, 1)
    true = _sim()
    dst = true.apply(src) + rng.normal(0, 1.0, (500, 2))
    bad = rng.random(500) < 0.3
    dst[bad] = rng.uniform(0, 640, (bad.sum(), 2))        # wrong-target detections
    m, inl = fit_image_map(src, dst, "similarity", thresh_px=5.0)
    assert inl[~bad].mean() > 0.95 and inl[bad].mean() < 0.05
    test = _pts(200, 2)
    assert np.median(np.linalg.norm(m.apply(test) - true.apply(test), axis=1)) < 0.3


def test_nan_rows_are_ignored_and_masked_out():
    src = _pts(100)
    dst = _sim().apply(src)
    src[::7] = np.nan
    m, inl = fit_image_map(src, dst, "similarity")
    assert not inl[::7].any() and inl[1::7].all()


def test_too_few_points_raise():
    with pytest.raises(ValueError):
        fit_image_map(_pts(3), _pts(3), "homography")


def test_model_selection_prefers_simple_map_when_truth_is_simple():
    rng = np.random.default_rng(3)
    src = _pts(600, 3)
    dst = _sim().apply(src) + rng.normal(0, 2.0, (600, 2))
    m, rep = select_image_map(src, dst)
    assert rep["chosen"] == "similarity", rep


def test_model_selection_picks_nonlinear_map_when_needed():
    src = _pts(600, 4)
    true = _fit_exact(src, _sim().apply(src) + 2e-5 * (src - 900) ** 2, "quadratic")
    rng = np.random.default_rng(4)
    dst = true.apply(src) + rng.normal(0, 0.5, (600, 2))
    m, rep = select_image_map(src, dst)
    assert rep["chosen"] == "quadratic", rep


def test_apply_boxes_scales_size_and_maps_centre():
    m = _sim(s=0.5, deg=0.0, t=(10, 20))
    b = np.array([[100, 200, 40, 20]])
    out = m.apply_boxes(b)
    assert np.allclose(out, [[10 + 0.5 * 100, 20 + 0.5 * 200, 20, 10]])


def test_warp_grid_is_inverse_of_apply():
    m = _sim()
    mx, my = m.warp_grid((512, 640), (1080, 1920))
    src = np.column_stack([mx[100, 200], my[100, 200]])
    assert np.allclose(m.apply(src), [[200, 100]], atol=1e-3)
    q = _fit_exact(_pts(), _sim().apply(_pts()) + 1e-5 * (_pts() - 900) ** 2, "quadratic")
    mx, my = q.warp_grid((512, 640), (1080, 1920))
    assert np.allclose(q.apply(np.column_stack([mx[300, 400], my[300, 400]])), [[400, 300]], atol=0.05)


def test_offset_tracker_follows_slow_drift_and_gates_wrong_detections():
    T = 600
    t = np.arange(T)
    drift = np.column_stack([20 * np.sin(t / 80), 8 * np.cos(t / 120)])
    rng = np.random.default_rng(5)
    r = drift + rng.normal(0, 1.0, (T, 2))
    bad = rng.random(T) < 0.1
    r[bad] += rng.choice([-1, 1], (bad.sum(), 2)) * rng.uniform(40, 120, (bad.sum(), 2))
    r[rng.random(T) < 0.2] = np.nan
    off, n, acc = OffsetTracker(window=5, mode="causal", gate_px=15).run(r)
    assert np.median(np.linalg.norm(off[20:] - drift[20:], axis=1)) < 2.0
    assert acc[bad & np.isfinite(r).all(1)].mean() < 0.1
    off_c, _, _ = OffsetTracker(window=5, mode="centered", gate_px=15).run(r)
    assert np.median(np.linalg.norm(off_c[20:] - drift[20:], axis=1)) <= np.median(
        np.linalg.norm(off[20:] - drift[20:], axis=1)) + 0.2


def test_causal_tracker_never_uses_the_current_or_future_frame():
    r = np.zeros((50, 2))
    r[30:] = 100.0  # a step: causal estimate at frame 30 must still be 0
    off, _, _ = OffsetTracker(window=5, mode="causal", gate_px=1e9).run(r)
    assert np.allclose(off[30], 0.0) and np.allclose(off[40], 100.0)


def _det_streams(true, T=800, p_miss=0.2, p_clutter=0.15, noise=1.0, seed=6, spread=True):
    rng = np.random.default_rng(seed)
    if spread:
        c_src = np.column_stack([900 + 600 * np.sin(np.arange(T) / 50), 540 + 300 * np.cos(np.arange(T) / 70)])
    else:
        c_src = np.column_stack([900 + 2 * rng.normal(size=T), 540 + 2 * rng.normal(size=T)])
    c_dst = true.apply(c_src) + rng.normal(0, noise, (T, 2))
    src, dst = [], []
    for t in range(T):
        s, d = [], []
        if rng.random() > p_miss:
            s.append([*(c_src[t] - [60, 35]), 120, 70, 0.9])
        if rng.random() > p_miss:
            d.append([*(c_dst[t] - [22, 13]), 44, 26, 0.9])
        if rng.random() < p_clutter:   # clutter in one camera only (bird, glint)
            d.append([*rng.uniform(0, 600, 2), 20, 20, 0.95])
        src.append(np.array(s).reshape(-1, 5))
        dst.append(np.array(d).reshape(-1, 5))
    return src, dst, c_src, c_dst


def test_self_calibration_without_labels_recovers_the_map():
    true = _sim()
    src, dst, c_src, c_dst = _det_streams(true)
    res = self_calibrate(src, dst)
    assert res.report["status"] == "ok"
    test = _pts(300, 7)
    assert np.median(np.linalg.norm(res.map.apply(test) - true.apply(test), axis=1)) < 0.5
    assert abs(res.report["scale"] - 0.37) < 0.005


def test_self_calibration_refuses_when_target_does_not_move_and_no_prior():
    src, dst, _, _ = _det_streams(_sim(), spread=False)
    res = self_calibrate(src, dst)
    assert res.report["status"] == "refused" and res.map is None


def test_self_calibration_falls_back_to_translation_with_a_prior_scale():
    true = _sim(deg=0.0)
    src, dst, _, _ = _det_streams(true, spread=False)
    res = self_calibrate(src, dst, prior_linear=true.params[:2, :2])
    assert res.report["status"] == "translation_only"
    assert np.allclose(res.map.params[:2, 2], true.params[:2, 2], atol=1.0)


def test_self_calibration_refuses_with_too_few_pairs():
    src, dst, _, _ = _det_streams(_sim(), T=40, p_miss=0.6)
    assert self_calibrate(src, dst).report["status"] == "refused"


def test_transfer_metrics_perfect_map_gives_iou_one():
    m = _sim()
    sb = np.array([[500, 400, 120, 70], [1000, 600, 90, 50]], float)
    db = m.apply_boxes(sb)
    r = transfer_metrics(m, sb, db)
    assert r["iou_ge_0.5"] == 1.0 and r["center_err_median_px"] < 1e-9
    assert np.allclose(box_iou(db, db), 1.0)
