import numpy as np

from sensync import Intrinsics, Pose, TimeModel


def test_time_model_roundtrip():
    tm = TimeModel(offset_s=0.037, drift=300e-6)
    t = np.linspace(0, 30, 7)
    assert np.allclose(tm.to_true(tm.to_sensor(t)), t, atol=1e-12)


def test_intrinsics_project_ray_roundtrip():
    K = Intrinsics(520, 520, 320, 180, 640, 360)
    pts = np.array([[10.0, -5.0, 200.0], [-30.0, 8.0, 150.0]])
    uv, z = K.project(pts)
    rays = K.ray(uv)
    expect = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    assert np.allclose(rays, expect, atol=1e-9)


def test_projection_behind_camera_is_nan():
    K = Intrinsics(500, 500, 320, 240, 640, 480)
    uv, _ = K.project(np.array([[0.0, 0.0, -5.0]]))
    assert np.isnan(uv).all()


def test_pose_apply_identity_and_translation():
    p = Pose(t=np.array([1.0, 2.0, 3.0]))
    assert np.allclose(p.apply(np.zeros((1, 3))), [[1, 2, 3]])
    q = Pose.from_dict(p.to_dict())
    assert np.allclose(q.t, p.t) and np.allclose(q.R, p.R)
