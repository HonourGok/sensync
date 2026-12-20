import json

import numpy as np
import pytest

import sensync  # noqa: F401
from sensync import TimeAlignStage
from sensync.consensus import ConsensusStage
from sensync.export import ExportStage, split_of
from sensync.labels import labels_from_track
from sensync.sim import build_recording, simulate
from sensync.spatial import SpatialAlignStage
from sensync.track.kalman import smooth_track
from sensync.track.stages import TrackFillStage


def test_smoother_recovers_a_smooth_curve_and_is_calibrated_when_dense():
    rng = np.random.default_rng(0)
    t = np.arange(0, 20, 1 / 30)
    truth = np.column_stack([300 + 50 * np.sin(t), 180 + 20 * np.cos(0.7 * t)])
    z = truth + rng.normal(0, 0.6, truth.shape)
    r = smooth_track(t[::2], z[::2], 0.6, t)
    e = np.linalg.norm(r["mean"] - truth, axis=1)
    assert np.median(e) < 0.6
    assert 0.5 < np.mean(np.abs(r["mean"] - truth) < r["std"][:, None]) < 0.95


def test_smoother_downweights_an_outlier():
    t = np.arange(0, 10, 0.1)
    z = np.column_stack([t * 5.0, np.zeros_like(t)])
    z[50] += [200.0, 200.0]
    r = smooth_track(t, z, 0.5, t[[50]])
    assert np.linalg.norm(r["mean"][0] - [25.0, 0.0]) < 3.0


def test_smoother_needs_three_points():
    with pytest.raises(ValueError):
        smooth_track([0.0, 1.0], np.zeros((2, 2)), 1.0, [0.5])


def test_labels_only_none_means_other_sensors_but_empty_list_means_none():
    sim = simulate(duration_s=20.0, seed=3)
    base = build_recording(sim)
    TimeAlignStage().run(base)
    SpatialAlignStage().run(base)
    out = {}
    for name, srcs in (("none", []), ("ev", ["ev1"])):
        rec = build_recording(sim)
        rec.streams = base.streams
        rec.labels = {"rgb1": labels_from_track(base.streams["rgb1"], every=100)}
        TrackFillStage("rgb1", sources=srcs, max_std_px=1e9).run(rec)
        assert rec.report[-1]["sources"] == srcs
        lab = rec.labels["rgb1"]
        m = lab.source != "gt"
        truth = sim.true_box("rgb1", lab.t_ns[m] / 1e9)
        out[name] = np.median(np.linalg.norm(lab.xywh[m, :2] - truth[:, :2], axis=1))
    assert out["ev"] < 1.5 < out["none"]  # a second sensor pins the gap, labels alone cannot


def test_consensus_flags_disagreement_and_index_keeps_eval_to_gt(tmp_path):
    sim = simulate(duration_s=20.0, seed=5)
    rec = build_recording(sim)
    TimeAlignStage().run(rec)
    SpatialAlignStage().run(rec)
    rec.labels = {s: labels_from_track(rec.streams[s], every=1) for s in ("rgb1", "ir1")}
    bad = rec.streams["ir1"].pose
    ConsensusStage("ev1", ["rgb1", "ir1"]).run(rec)
    r = rec.report[-1]
    assert r["n"] > 0 and r["disputed"] / r["n"] < 0.05
    # break one source's pose by 3 degrees: the two candidates must now disagree and be flagged
    from sensync.schema import Pose
    rec.streams["ir1"].pose = Pose.from_euler_deg(yaw=3.0) if False else Pose(R=bad.R @ Pose.from_euler_deg(yaw=3.0).R, t=bad.t)
    rec.labels.pop("ev1")
    ConsensusStage("ev1", ["rgb1", "ir1"], max_disagree_px=3.0).run(rec)
    assert rec.report[-1]["disputed"] / rec.report[-1]["n"] > 0.5
    ExportStage(format="index", out=str(tmp_path)).run(rec)
    rows = [json.loads(x) for x in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert {r["split"] for r in rows} == {split_of(rec.id)}
    assert all(r["eval_ok"] == (r["source"] == "gt") for r in rows)
    assert any(not r["eval_ok"] for r in rows) and any(r["eval_ok"] for r in rows)


# --- regressions found by the Opus review (each reproduced a real fault) ---------------------------------------

def test_filter_start_is_not_pinned_to_pixel_zero():
    t = np.array([0.0, 3.3, 6.6, 9.9])
    z = np.tile([500.0, 300.0], (4, 1))
    r = smooth_track(t, z, 0.6, np.arange(0, 9.9, 0.5))
    assert np.abs(r["mean"] - [500.0, 300.0]).max() < 2.0


def test_track_fill_ignores_other_sensors_when_target_clock_not_applied():
    sim = simulate(duration_s=20.0, seed=3, offsets_ms={"rgb1": 400.0})
    rec = build_recording(sim)
    TimeAlignStage().run(rec)
    SpatialAlignStage().run(rec)
    rec.streams["rgb1"].clock.status = "weak"
    rec.labels = {"rgb1": labels_from_track(rec.streams["rgb1"], every=100)}
    TrackFillStage("rgb1", sources=["ev1"], max_std_px=1e9).run(rec)
    assert rec.report[-1]["sources"] == []
    assert any("not applied" in w for w in rec.warnings)


def test_fill_is_per_track_not_per_instant():
    from sensync.labels import LabelFillStage
    from sensync.schema import Box2DLabels
    sim = simulate(duration_s=10.0, seed=1)
    rec = build_recording(sim)
    s = rec.streams["rgb1"]
    a = labels_from_track(s, track_id=0, every=1)
    b = labels_from_track(s, track_id=1, every=5)
    rec.labels = {"rgb1": Box2DLabels.concat([a, b])}
    LabelFillStage().run(rec)
    lab = rec.labels["rgb1"]
    assert (lab.track_id == 1).sum() > 0.9 * s.n


def test_derived_boxes_are_not_reinterpolated():
    from sensync.labels import LabelFillStage
    sim = simulate(duration_s=10.0, seed=1)
    rec = build_recording(sim)
    rec.labels = {"rgb1": labels_from_track(rec.streams["rgb1"], every=30)}
    LabelFillStage().run(rec)
    n1 = len(rec.labels["rgb1"])
    LabelFillStage().run(rec)
    assert len(rec.labels["rgb1"]) == n1 and set(rec.labels["rgb1"].source) <= {"gt", "interpolated"}


def test_consensus_keeps_one_box_per_instant_and_refuses_multi_track(tmp_path):
    from sensync.schema import Box2DLabels
    sim = simulate(duration_s=15.0, seed=5)
    rec = build_recording(sim)
    TimeAlignStage().run(rec)
    SpatialAlignStage().run(rec)
    rec.labels = {s: labels_from_track(rec.streams[s], every=1) for s in ("rgb1", "ir1")}
    rec.labels["ev1"] = labels_from_track(rec.streams["ev1"], every=1) if "wh" in rec.streams["ev1"].data else rec.labels.get("ev1")
    ConsensusStage("ev1", ["rgb1", "ir1"]).run(rec)
    ConsensusStage("ev1", ["rgb1", "ir1"]).run(rec)  # twice: must be idempotent
    lab = rec.labels["ev1"]
    assert len(set(zip(lab.t_ns.tolist(), lab.track_id.tolist()))) == len(lab)
    assert np.isfinite(lab.xywh).all()
    two = Box2DLabels.concat([rec.labels["rgb1"], Box2DLabels("rgb1", rec.labels["rgb1"].t_ns[:5], np.full(5, 9), rec.labels["rgb1"].xywh[:5],
                                                              np.full(5, "gt", dtype="U12"), np.ones(5))])
    rec.labels = {"rgb1": two, "ir1": rec.labels["ir1"]}
    ConsensusStage("ev1", ["rgb1", "ir1"]).run(rec)
    assert any("several track ids" in w for w in rec.warnings)


def test_export_does_not_attach_late_labels_to_a_neighbour_frame(tmp_path):
    from sensync.export import nearest_frame
    sim = simulate(duration_s=5.0, seed=1)
    s = build_recording(sim).streams["rgb1"]
    t = np.array([s.t_ns[3] + 1000, s.t_ns[-1] + 10**9, s.t_ns[0] - 10**9])
    j, near = nearest_frame(s, t)
    assert near.tolist() == [True, False, False] and j[0] == 3


def test_reference_clock_status_is_set_even_when_all_others_are_given():
    from sensync.schema import ClockModel
    sim = simulate(duration_s=10.0, seed=2)
    rec = build_recording(sim)
    for sid, s in rec.streams.items():
        if sid != "ev1":
            s.clock = ClockModel(0.0, "given")
    TimeAlignStage(reference="ev1").run(rec)
    assert rec.streams["ev1"].clock.status == "reference"


def test_fused_track_survives_the_event_camera_losing_the_target():
    from sensync.schema import Intrinsics
    from sensync.sim import default_suite, make_trajectory
    from sensync.sim.synthetic import T_START
    from sensync.track.fuse import FuseTracksStage
    specs = default_suite()
    specs["ev1"].intrinsics = Intrinsics(1500, 1500, 173, 130, 346, 260)  # +-6.6 deg: the target leaves it
    sim = simulate(duration_s=60.0, seed=1, traj=make_trajectory(60.0, seed=1, accel_sigma=8.0), specs=specs)
    rec = build_recording(sim)
    TimeAlignStage().run(rec)
    SpatialAlignStage().run(rec)
    FuseTracksStage().run(rec)
    F = rec.fused
    assert "rad1" not in F.used or rec.streams["rad1"].pose is not None
    d = specs["ev1"].pose.apply(sim.traj(F.t_ns / 1e9 - T_START))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    err = np.arccos(np.clip(np.sum(d * F.los, axis=1), -1, 1)) * 1e3
    blind_but_covered = ~F.seen_by["ev1"] & (F.seen_by["rgb1"] | F.seen_by["ir1"])
    assert blind_but_covered.mean() > 0.3  # the scenario really exercises the handoff
    assert np.median(err[blind_but_covered]) < 1.0  # mrad
    nobody = ~np.any([F.seen_by[k] for k in F.seen_by], axis=0)
    if nobody.any():  # when nobody sees it the track must say so through a larger std
        assert F.std_mrad[nobody].mean() > 3 * F.std_mrad[~nobody].mean()


def test_fuse_tracks_skips_streams_without_pose_or_clock():
    from sensync.track.fuse import FuseTracksStage
    sim = simulate(duration_s=10.0, seed=1)
    rec = build_recording(sim)  # nothing aligned
    FuseTracksStage().run(rec)
    assert rec.fused is None and any("no usable stream" in w for w in rec.warnings)


def _truth_aligned_multi(duration=15.0, seed=0, centers=((-45, 0, 180), (45, 0, 180)), fa=0.6):
    """Multi-target recording whose clocks/poses are set from the simulator's truth (tests the associator alone)."""
    from sensync.schema import ClockModel, Pose
    from sensync.sim import make_trajectory
    from sensync.sim.multi import build_recording_multi, simulate_multi
    trajs = [make_trajectory(duration, seed=seed + i + 1, center=c) for i, c in enumerate(centers)]
    sim = simulate_multi(trajs, duration, seed=seed, false_alarms_per_s=fa)
    rec = build_recording_multi(sim)
    ref = sim.specs["ev1"]
    for sid, s in rec.streams.items():
        sp = sim.specs[sid]
        s.clock = ClockModel(sp.time_model.offset_s, "given")
        s.pose = Pose(R=sp.pose.R @ ref.pose.R.T)
    return sim, rec


def test_associator_keeps_two_targets_apart_and_ignores_clutter():
    from sensync.track.mot import AssociateTracksStage
    sim, rec = _truth_aligned_multi()
    AssociateTracksStage().run(rec)
    M = rec.mot
    assert len(M.tracks) == 2
    for tid in M.tracks:
        gts = np.concatenate([sim.gt[s][M.assign[s] == tid] for s in rec.streams])
        assert np.mean(gts == np.bincount(gts[gts >= 0]).argmax()) > 0.99  # one track = one target
    n_cl = sum(int((sim.gt[s] == -1).sum()) for s in rec.streams)
    cl_in = sum(int(((sim.gt[s] == -1) & (M.assign[s] >= 0)).sum()) for s in rec.streams)
    assert cl_in < 0.1 * max(n_cl, 1)


def test_associator_needs_aligned_streams():
    from sensync.sim.multi import build_recording_multi, simulate_multi
    from sensync.sim import make_trajectory
    from sensync.track.mot import AssociateTracksStage
    rec = build_recording_multi(simulate_multi([make_trajectory(5.0, seed=1)], 5.0))
    AssociateTracksStage().run(rec)
    assert rec.mot is None and any("no usable stream" in w for w in rec.warnings)


def test_stabilize_removes_common_camera_motion_and_keeps_relative_geometry():
    from sensync.registry import DRIVERS
    from sensync.schema import ClockModel, Pose
    from sensync.track.stabilize import StabilizeStage, frame_shift
    rng = np.random.default_rng(0)
    base = rng.uniform(50, 590, (30, 2))
    cam = np.cumsum(rng.normal(0, 6.0, (80, 2)), axis=0)        # a shaking camera: up to ~15 px per frame
    rows = []
    for f in range(80):
        keep = rng.random(30) < 0.9
        pts = base[keep] + cam[f] + rng.normal(0, 0.3, (keep.sum(), 2))
        rows += [(f, p[0], p[1]) for p in pts]
    tab = {"t_ns": np.array([int(r[0] * 4e7) for r in rows]), "u": np.array([r[1] for r in rows]), "v": np.array([r[2] for r in rows])}
    cfg = {"id": "c", "driver": "thermal_camera", "reader": "npz", "path": "x", "time_unit": "ns", "pose": "unknown",
           "resolution": [640, 512], "columns": {"t": "t_ns", "u": "u", "v": "v"}}
    s = DRIVERS["thermal_camera"]().ingest(tab, cfg); s.clock = ClockModel(0.0, "given"); s.pose = Pose()
    from sensync.schema import Recording
    rec = StabilizeStage().run(Recording(id="r", streams={"c": s}, reference="c"))
    out = rec.streams["c"].data["uv"]
    f = np.round(rec.streams["c"].t_ns / 4e7).astype(int)
    sd = [np.std(out[f == k] - 0, axis=0) for k in range(5)]   # not used for the assertion; the residual per target is
    resid = out - (np.array([base[0]]) * 0)                    # positions should be frame independent up to noise: compare frames
    A, B = out[f == 10], out[f == 60]
    sh, n = frame_shift(A, B)
    assert sh is not None and np.linalg.norm(sh) < 1.5         # after stabilisation frames 10 and 60 are no longer shifted
    assert "uv_raw" in rec.streams["c"].data and rec.streams["c"].meta["stabilize"]["held"] <= 2


def test_merge_ignores_coasting_tracks_in_a_dense_swarm():
    from sensync.registry import DRIVERS
    from sensync.schema import ClockModel, Pose, Recording
    from sensync.track.mot import AssociateTracksStage
    rng = np.random.default_rng(1)
    base = np.array([[100 + 30 * i, 200 + 12 * (i % 2)] for i in range(10)], float)    # 10 targets 30 px apart, static
    rows = []
    for f in range(200):
        for k, p in enumerate(base):
            if (k == 3 and 60 < f < 140):                                              # target 3 is missed for 3 s
                continue
            rows.append((f, p[0] + rng.normal(0, 0.4), p[1] + rng.normal(0, 0.4), k))
    tab = {"t_ns": np.array([int(r[0] * 4e7) for r in rows]), "u": np.array([r[1] for r in rows]), "v": np.array([r[2] for r in rows])}
    cfg = {"id": "c", "driver": "thermal_camera", "reader": "npz", "path": "x", "time_unit": "ns", "pose": "unknown",
           "resolution": [640, 512], "columns": {"t": "t_ns", "u": "u", "v": "v"}}
    s = DRIVERS["thermal_camera"]().ingest(tab, cfg); s.clock = ClockModel(0.0, "given"); s.pose = Pose()
    rec = AssociateTracksStage().run(Recording(id="r", streams={"c": s}, reference="c"))
    a = rec.mot.assign["c"]; truth = np.array([r[3] for r in rows])
    ids = {k: set(a[(truth == k) & (a >= 0)]) for k in range(10)}
    assert all(len(v) == 1 for v in ids.values()) and len({next(iter(v)) for v in ids.values()}) == 10   # 10 targets, 10 distinct tracks


def test_assign_online_never_labels_before_confirmation_and_never_revises():
    from sensync.registry import DRIVERS
    from sensync.schema import ClockModel, Pose, Recording
    from sensync.track.mot import AssociateTracksStage
    rng = np.random.default_rng(2)
    rows = [(f, 300 + rng.normal(0, 0.3), 250 + rng.normal(0, 0.3)) for f in range(40)]       # one target, seen from frame 0
    tab = {"t_ns": np.array([int(r[0] * 4e7) for r in rows]), "u": np.array([r[1] for r in rows]), "v": np.array([r[2] for r in rows])}
    cfg = {"id": "c", "driver": "thermal_camera", "reader": "npz", "path": "x", "time_unit": "ns", "pose": "unknown",
           "resolution": [640, 512], "columns": {"t": "t_ns", "u": "u", "v": "v"}}
    s = DRIVERS["thermal_camera"]().ingest(tab, cfg); s.clock = ClockModel(0.0, "given"); s.pose = Pose()
    st = AssociateTracksStage(n_confirm=3)
    rec = st.run(Recording(id="r", streams={"c": s}, reference="c"))
    on, off = rec.mot.assign_online["c"], rec.mot.assign["c"]
    assert (on[:2] == -1).all() and (on[2:] == off[2:]).all()        # first n_confirm-1 samples: no id online
    assert (off[:2] >= 0).all()                                      # the offline labelling gave them the id retroactively
