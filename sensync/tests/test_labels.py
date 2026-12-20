import numpy as np
import pytest

from sensync import Box2DLabels, load_manifest
from sensync.labels import LabelFillStage, interp_boxes, labels_from_track
from sensync.sim import build_recording, simulate


def _lab(t_s, xywh, tid=0, sid="c"):
    t = np.asarray(t_s, dtype=float)
    n = len(t)
    return Box2DLabels(sid, np.round(t * 1e9).astype(np.int64), np.full(n, tid), np.asarray(xywh, dtype=float),
                       np.full(n, "gt", dtype="U12"), np.ones(n))


def test_linear_motion_is_interpolated_exactly_by_every_method():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    lab = _lab(t, [[10 * x, 5 * x, 4, 2] for x in t])
    q = np.round(np.array([0.5, 1.25, 2.9]) * 1e9).astype(np.int64)
    for m in ("linear", "pchip", "cubic"):
        xywh, valid, bracket, nearest = interp_boxes(lab, 0, q, m)
        assert valid.all()
        assert np.allclose(xywh[:, 0], [5, 12.5, 29], atol=1e-9)
        assert np.allclose(bracket, 1.0) and np.allclose(nearest, [0.5, 0.25, 0.1])


def test_no_extrapolation_outside_the_labelled_span():
    lab = _lab([1.0, 2.0], [[0, 0, 1, 1], [1, 1, 1, 1]])
    _, valid, bracket, _ = interp_boxes(lab, 0, np.array([0.5e9, 1.5e9, 2.5e9], dtype=np.int64))
    assert valid.tolist() == [False, True, False] and np.isinf(bracket[[0, 2]]).all()


def test_tracks_are_interpolated_independently():
    lab = Box2DLabels.concat([_lab([0, 2], [[0, 0, 1, 1], [2, 0, 1, 1]], tid=1),
                              _lab([0, 2], [[100, 0, 1, 1], [100, 2, 1, 1]], tid=2)])
    q = np.array([1_000_000_000], dtype=np.int64)
    assert interp_boxes(lab, 1, q)[0][0, :2].tolist() == [1.0, 0.0]
    assert interp_boxes(lab, 2, q)[0][0, :2].tolist() == [100.0, 1.0]


def test_labels_need_box_sizes():
    rec = build_recording(simulate(duration_s=6.0, seed=0))
    with pytest.raises(ValueError, match="box sizes"):
        labels_from_track(rec.streams["rad1"])


def test_fill_stage_keeps_gt_marks_provenance_and_respects_max_gap():
    rec = build_recording(simulate(duration_s=20.0, seed=0))
    s = rec.streams["rgb1"]
    rec.labels["rgb1"] = labels_from_track(s, every=15)  # 0.5 s apart
    n_gt = len(rec.labels["rgb1"])
    LabelFillStage(max_gap_s=1.0).run(rec)
    lab = rec.labels["rgb1"]
    assert (lab.source == "gt").sum() == n_gt and (lab.source == "interpolated").sum() > n_gt
    assert np.all(np.diff(lab.t_ns) >= 0)
    gt_conf, ip_conf = lab.confidence[lab.source == "gt"], lab.confidence[lab.source == "interpolated"]
    assert gt_conf.min() == 1.0 and 0 < ip_conf.max() < 1.0
    # an interval longer than max_gap_s stays unlabelled
    rec.labels["rgb1"] = labels_from_track(s, every=100)  # 3.3 s apart
    LabelFillStage(max_gap_s=1.0).run(rec)
    assert (rec.labels["rgb1"].source == "interpolated").sum() == 0


def test_interpolation_error_on_simulated_flight_stays_near_label_noise():
    """Measured: gap 0.5 s -> median 0.65 px (hard manoeuvre). Bound is loose on purpose."""
    sim = simulate(duration_s=30.0, seed=1)
    rec = build_recording(sim)
    s = rec.streams["rgb1"]
    lab = labels_from_track(s, every=15)
    xywh, valid, _, nearest = interp_boxes(lab, 0, s.t_ns, "cubic")
    held = valid & (nearest > 0)
    truth = sim.true_box("rgb1", s.t_ns / 1e9)
    assert np.median(np.linalg.norm(xywh[held, :2] - truth[held, :2], axis=1)) < 1.5
