import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sensync import (Box2DLabels, ClockModel, Intrinsics, Pose, SensorType, TimeAlignStage, TrackStream)
from sensync.labels import labels_from_track
from sensync.sim import build_recording, make_trajectory, simulate
from sensync.spatial import LabelTransferStage, SpatialAlignStage, kabsch, rotation_error_deg


def _true_clocks(sim, rec):
    for sid, s in rec.streams.items():
        s.clock = ClockModel(0.0, "reference") if sid == sim.reference else ClockModel(
            sim.true_delay_s(sid, 25.0), "ok")


def test_kabsch_recovers_an_exact_rotation():
    rng = np.random.default_rng(0)
    R = Rotation.from_euler("zyx", [3.0, -2.0, 1.5], degrees=True).as_matrix()
    a = rng.normal(size=(500, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    assert np.allclose(kabsch(a, a @ R.T), R, atol=1e-12)  # (arccos-based angle is only good to ~1e-6 deg)


def test_transfer_geometry_is_exact_between_two_cameras():
    """Same world point seen by two different cameras (different K, rotated): the transferred centre must equal
    the target camera's own projection, and the size scales with the focal-length ratio."""
    Ks = Intrinsics(500, 500, 320, 180, 640, 360)
    Kt = Intrinsics(250, 250, 173, 130, 346, 260)
    Rt = Rotation.from_euler("zyx", [1.0, 2.0, -1.0], degrees=True).as_matrix()
    t_ns = np.arange(0, 2_000_000_000, 100_000_000, dtype=np.int64)
    X = np.column_stack([np.linspace(-20, 20, len(t_ns)), np.linspace(5, -5, len(t_ns)), np.full(len(t_ns), 200.0)])
    uv_s, _ = Ks.project(X)
    uv_t, _ = Kt.project(X @ Rt.T)
    S = TrackStream(id="s", sensor_type=SensorType.RGB, driver="rgb_camera", t_ns=t_ns, data={"uv": uv_s},
                    intrinsics=Ks, pose=Pose(), clock=ClockModel(0.0, "reference"))
    T = TrackStream(id="t", sensor_type=SensorType.EVENT, driver="event_camera", t_ns=t_ns,
                    data={"uv": uv_t}, intrinsics=Kt, pose=Pose(R=Rt), clock=ClockModel(0.0, "ok"))
    from sensync import Recording
    rec = Recording(id="x", streams={"s": S, "t": T})
    rec.labels["s"] = Box2DLabels("s", t_ns, np.zeros(len(t_ns), np.int64),
                                  np.column_stack([uv_s, np.full(len(t_ns), 10.0), np.full(len(t_ns), 4.0)]),
                                  np.full(len(t_ns), "gt", dtype="U12"), np.ones(len(t_ns)))
    LabelTransferStage(sources=["s"], targets=["t"], method="linear").run(rec)
    out = rec.labels["t"]
    assert len(out) == len(t_ns)
    assert np.allclose(out.xywh[:, :2], uv_t, atol=1e-6)
    assert np.allclose(out.xywh[:, 2], 5.0) and np.allclose(out.xywh[:, 3], 2.0)
    assert set(out.source) == {"transferred"}


def test_rotation_recovered_with_true_clocks():
    sim = simulate(duration_s=30.0, seed=0)
    rec = build_recording(sim)
    _true_clocks(sim, rec)
    SpatialAlignStage().run(rec)
    for sid, bound in (("rgb1", 0.3), ("ir1", 0.3), ("rad1", 0.5)):
        assert rec.streams[sid].pose is not None, sid
        assert rotation_error_deg(rec.streams[sid].pose.R, sim.true_rotation(sid)) < bound


def test_tiny_target_motion_is_refused_not_guessed():
    """LOS spread 0.4 deg -> measured rotation errors up to 2.9 deg: the stage must say 'weak' and set no pose."""
    sim = simulate(duration_s=30.0, seed=0, traj=make_trajectory(30.0, seed=0, accel_sigma=0.25))
    rec = build_recording(sim)
    _true_clocks(sim, rec)
    SpatialAlignStage().run(rec)
    for sid in ("rgb1", "ir1"):
        assert rec.streams[sid].meta["spatial_estimate"]["status"] == "weak"
        assert rec.streams[sid].pose is None
    assert any("not applied" in w and "LOS spread" in w for w in rec.warnings)


def test_spatial_align_needs_time_alignment_first():
    sim = simulate(duration_s=20.0, seed=0)
    rec = build_recording(sim)  # no clocks applied
    rec.streams["ev1"].clock = ClockModel(0.0, "reference")
    SpatialAlignStage().run(rec)
    assert rec.streams["rgb1"].pose is None
    assert any("no reliable time alignment" in w for w in rec.warnings)


def test_pose_given_in_the_manifest_is_never_overwritten():
    sim = simulate(duration_s=20.0, seed=0)
    rec = build_recording(sim)
    _true_clocks(sim, rec)
    given = Pose.from_euler_deg(yaw=5.0)
    rec.streams["rgb1"].pose = given
    SpatialAlignStage().run(rec)
    assert rec.streams["rgb1"].pose is given


def test_transfer_refuses_unaligned_or_uncalibrated_targets():
    sim = simulate(duration_s=12.0, seed=0)
    rec = build_recording(sim)
    rec.labels["rgb1"] = labels_from_track(rec.streams["rgb1"])
    LabelTransferStage(sources=["rgb1"], targets=["ev1"]).run(rec)
    assert "ev1" not in rec.labels and any("lacks intrinsics, pose or time alignment" in w for w in rec.warnings)


@pytest.fixture(scope="module")
def pipeline_rec():
    sim = simulate(duration_s=30.0, seed=2)
    rec = build_recording(sim)
    TimeAlignStage().run(rec)
    SpatialAlignStage().run(rec)
    for sid in ("rgb1", "ir1"):
        rec.labels[sid] = labels_from_track(rec.streams[sid])
    LabelTransferStage(sources=["rgb1", "ir1"], targets=["ev1"]).run(rec)
    return sim, rec


def test_labels_transferred_to_event_camera_are_accurate_and_unique(pipeline_rec):
    """Measured (bench/spatial_transfer.py): centre error median 0.34 px on a 1.4 px wide event target."""
    sim, rec = pipeline_rec
    lab = rec.labels["ev1"]
    assert len(lab) > 0.9 * rec.streams["ev1"].n
    assert len(set(zip(lab.t_ns.tolist(), lab.track_id.tolist()))) == len(lab)  # one label per instant
    truth = sim.true_box("ev1", lab.t_ns / 1e9)
    err = np.linalg.norm(lab.xywh[:, :2] - truth[:, :2], axis=1)
    assert np.median(err) < 1.0
    assert np.all((lab.confidence > 0) & (lab.confidence <= 1))
