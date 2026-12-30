"""python -m pytest test_multi.py : synthetic checks, no data needed."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

import calib
from data import SENSORS, break_sensor
from lidar import clusters, detect
from tracker import run


class FakeCam:
    def __call__(self, X):
        X = np.atleast_2d(X)
        return np.c_[640 + 470 * X[:, 0] / (X[:, 1] + 20), 480 - 470 * X[:, 2] / (X[:, 1] + 20)]


def path(t):
    return np.c_[4 * np.sin(t / 6), 5 + 4 * np.cos(t / 9), 8 + 3 * np.sin(t / 11)]


def scene(shift=None, freeze=None):
    g, m = np.random.default_rng(0), {}
    for i, k in enumerate(SENSORS):
        t = np.arange(0, 80, 0.2) + 0.03 * i
        z = path(t)
        if k == shift:
            z = z + (t > 30)[:, None] * [1.2, -0.6, 0.67]
        z = FakeCam()(z) + g.normal(0, 2, (len(t), 2)) if k == "cam" else z + g.normal(0, 0.05, z.shape)
        if k == freeze:
            z[t > 30] = z[t > 30][0]
        m[k] = {"t": t, "z": z, "p": np.full(len(t), 0.9), "s": np.full(len(t), 0.15), "n": np.full(len(t), 9.0)}
    return m


GRID = np.arange(3, 79, 0.1)


def errors(m, **k):
    o = run(m, FakeCam(), GRID, **k)
    return np.array([np.linalg.norm(o[t][0] - path(np.array([t]))[0]) if t in o else np.nan for t in GRID])


def test_healthy_and_every_subset_with_a_3d_sensor():
    for c in (("avia",), ("mid", "cam"), ("radar", "avia"), tuple(SENSORS)):
        for learned in (False, True):
            assert np.nanmedian(errors(scene(), sensors=c, learned=learned)) < 0.15
    assert np.isnan(errors(scene(), sensors=("cam",))).all()          # one camera cannot know the distance


def test_self_check_finds_and_repairs_a_moved_sensor():
    log = []
    e = errors(scene(shift="mid"), check=True, log=log)
    assert any(k == "mid" and w == "set aside" for _, k, w in log)
    assert not any(k != "mid" and w == "set aside" for _, k, w in log)
    assert any(k == "mid" and w.startswith("repaired") for _, k, w in log)
    assert np.nanmedian(e[GRID > 50]) < 0.2


def test_self_check_is_quiet_when_healthy_and_skips_frozen():
    log = []
    errors(scene(), check=True, log=log)
    assert not log
    e = errors(scene(freeze="radar"), check=True, log=log)
    assert [w for _, k, w in log] == ["frozen"] and np.nanmax(e) < 1


def test_calibration_recovers_transform_and_lag():
    T = np.arange(0, 60, 0.1)
    t = np.arange(5, 50, 0.13)
    R, o = Rot.from_euler("zy", [165, 2], degrees=True).as_matrix(), np.array([0.1, 0.2, -0.1])
    x = (path(t - 0.3) - o) @ R
    b = calib.fit([(t, x, T, path(T))])
    assert abs(b["lag"] - 0.3) < 0.051 and np.abs(b["R"] - R).max() < 0.02 and np.abs(b["t"] - o).max() < 0.1


def test_faults_touch_only_one_sensor_after_t0():
    m = {k: {"t": np.arange(50.0), "xyz": np.random.default_rng(1).normal(size=(50, 3)), "n": np.ones(50), "size": np.zeros((50, 3))} for k in SENSORS[:3]}
    m["cam"] = {"t": np.arange(50.0), "uv": np.random.default_rng(2).uniform(0, 900, (50, 2))}
    for k in SENSORS:
        x = "uv" if k == "cam" else "xyz"
        for f in ("dropout", "freeze", "clock", "shift", "turn", "ghosts"):
            b = break_sensor(m, k, f, 20)
            assert all(b[q] is m[q] for q in SENSORS if q != k)
            assert np.array_equal(b[k][x][:20], m[k][x][:20]) and (np.diff(b[k]["t"]) >= 0).all()
            assert len(b[k]["t"]) != 50 or not (np.array_equal(b[k][x], m[k][x]) and np.array_equal(b[k]["t"], m[k]["t"]))


def test_lidar_keeps_the_drone_and_drops_scenery():
    g = np.random.default_rng(0)
    wall, t = g.uniform([5, -3, 0], [5.3, 3, 3], (400, 3)), np.arange(0, 40, 0.2)
    P = [np.r_[wall + g.normal(0, 0.01, wall.shape), path(np.array([a])) + g.normal(0, 0.1, (12, 3))] for a in t]
    D, n = detect(t, P)
    e = np.linalg.norm(D[:, 1:4] - path(D[:, 0]), axis=1)
    assert n > 0 and np.mean(e < 0.3) > 0.9 and len(np.unique(D[:, 0])) > 0.8 * len(t)
    assert clusters(np.zeros((0, 3))) == []
