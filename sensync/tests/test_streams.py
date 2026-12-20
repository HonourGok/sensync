import numpy as np
import pytest
import yaml
from PIL import Image

from sensync import EventStream, FrameStream, TimeAlignStage, TrackStream, load_manifest
from sensync.sim import build_recording, simulate


def _manifest(tmp_path, streams, **top):
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump({"streams": streams, **top}))
    return p


def test_event_stream_slice_returns_views_not_copies(tmp_path):
    rng = np.random.default_rng(0)
    t = np.sort(rng.integers(0, 10_000_000, 5000)).astype(np.int64)
    np.savez(tmp_path / "ev.npz", t=t, x=rng.integers(0, 346, 5000), y=rng.integers(0, 260, 5000),
             p=rng.integers(0, 2, 5000))
    rec = load_manifest(_manifest(tmp_path, [{
        "id": "ev", "driver": "event_camera", "kind": "events", "reader": "npz", "path": "ev.npz", "time_unit": "ns",
        "resolution": [346, 260]}]))
    s = rec.streams["ev"]
    assert isinstance(s, EventStream) and s.n == 5000
    ts, xs, ys, ps = s.slice(2_000_000, 3_000_000)
    expect = (t >= 2_000_000) & (t < 3_000_000)
    assert len(ts) == expect.sum() and np.array_equal(ts, t[expect])
    assert np.shares_memory(ts, s.t_ns) and np.shares_memory(xs, s.x)  # no copy


def test_events_with_unsorted_times_are_sorted_and_reported(tmp_path):
    np.savez(tmp_path / "ev.npz", t=np.array([30, 10, 20]), x=np.array([3, 1, 2]), y=np.array([3, 1, 2]))
    rec = load_manifest(_manifest(tmp_path, [{
        "id": "ev", "driver": "event_camera", "kind": "events", "reader": "npz", "path": "ev.npz", "time_unit": "ns"}]))
    s = rec.streams["ev"]
    assert s.t_ns.tolist() == [10, 20, 30] and s.x.tolist() == [1, 2, 3]
    assert any("not sorted" in w for w in rec.warnings)


def test_frame_stream_is_lazy_and_reads_npy_and_png(tmp_path):
    d = tmp_path / "frames"
    d.mkdir()
    imgs = [np.full((4, 6), v, dtype=np.uint8) for v in (10, 20, 30)]
    for i, im in enumerate(imgs):
        Image.fromarray(im).save(d / f"{1000 * (i + 1)}.png")  # stems are timestamps in ms
    rec = load_manifest(_manifest(tmp_path, [{
        "id": "cam", "driver": "rgb_camera", "kind": "frames", "reader": "image_folder", "path": "frames",
        "reader_args": {"glob": "*.png", "time_from_stem": True}, "time_unit": "ms"}]))
    s = rec.streams["cam"]
    assert isinstance(s, FrameStream) and s.t_ns.tolist() == [1_000_000_000, 2_000_000_000, 3_000_000_000]
    assert np.array_equal(s.read(1), imgs[1])
    np.save(d / "x.npy", imgs[2])
    s.paths[0] = str(d / "x.npy")
    assert np.array_equal(s.read(0), imgs[2])


def test_image_folder_needs_a_time_source(tmp_path):
    (tmp_path / "f").mkdir()
    Image.fromarray(np.zeros((2, 2), np.uint8)).save(tmp_path / "f" / "a.png")
    with pytest.raises(ValueError, match="time_from_stem"):
        load_manifest(_manifest(tmp_path, [{
            "id": "cam", "driver": "rgb_camera", "kind": "frames", "reader": "image_folder", "path": "f"}]))


def test_given_clock_offset_is_applied_and_marked(tmp_path):
    (tmp_path / "r.csv").write_text("t_ns,u,v\n1000000000,1,1\n2000000000,2,2\n")
    rec = load_manifest(_manifest(tmp_path, [{
        "id": "c", "driver": "rgb_camera", "reader": "csv", "path": "r.csv", "clock_offset_s": 0.25}]))
    s = rec.streams["c"]
    assert s.clock.status == "given"
    assert s.t_aligned_ns.tolist() == [750_000_000, 1_750_000_000]
    assert s.t_ns.tolist() == [1_000_000_000, 2_000_000_000]  # recorded times are never overwritten


def test_wrong_kind_for_driver_fails_loudly(tmp_path):
    (tmp_path / "r.csv").write_text("t_ns,x,y,z\n1,1,1,50\n")
    with pytest.raises(ValueError, match="only supports kind 'track'"):
        load_manifest(_manifest(tmp_path, [{
            "id": "r", "driver": "radar_4d", "kind": "events", "reader": "csv", "path": "r.csv"}]))
    with pytest.raises(ValueError, match="needs an event camera"):
        load_manifest(_manifest(tmp_path, [{
            "id": "c", "driver": "rgb_camera", "kind": "events", "reader": "csv", "path": "r.csv"}]))


def test_time_align_skips_non_track_streams_with_a_warning(tmp_path):
    sim = simulate(duration_s=12.0, seed=0)
    rec = build_recording(sim)
    rec.streams["raw_ev"] = EventStream(
        id="raw_ev", sensor_type=rec.streams["ev1"].sensor_type, driver="event_camera",
        t_ns=np.arange(100, dtype=np.int64), x=np.zeros(100, np.int16), y=np.zeros(100, np.int16))
    TimeAlignStage().run(rec)
    assert any("'raw_ev' is a 'events' stream" in w for w in rec.warnings)
    assert rec.streams["raw_ev"].clock.status == "unknown"
    assert isinstance(rec.streams["rgb1"], TrackStream)


# --- MMAUD-style data: one .npy per timestamp, scans with static clutter, metric positions -------------------------

def _write_scans(folder, t0=1692846887.0, n=240, hz=15.0, seed=0):
    rng = np.random.default_rng(seed)
    folder.mkdir()
    static = np.array([[-4.4, -1.6, 4.6], [-4.3, 0.1, 4.7], [8.3, -1.5, 7.2], [7.6, 1.1, 7.0]])
    truth = []
    for i in range(n):
        t = t0 + i / hz
        c = np.array([2.0 + 3.0 * np.sin(0.3 * (i / hz)), 0.5, 10.0 + 2.0 * np.cos(0.2 * (i / hz))])
        truth.append(c)
        tgt = c + rng.normal(0, 0.1, (5, 3)) if i % 3 else np.empty((0, 3))  # target seen in 2 of 3 scans
        pts = np.vstack([np.repeat(static + rng.normal(0, 0.03, static.shape), 6, axis=0), tgt])
        np.save(folder / f"{t:.6f}.npy", pts)
    return np.array(truth)


def test_npy_folder_reader_parses_stems_exactly_and_refuses_pickles(tmp_path):
    from sensync.registry import READERS
    _write_scans(tmp_path / "r", n=5)
    out = READERS["npy_folder"](str(tmp_path / "r"))
    assert out["t_ns"].dtype == np.int64 and out["t_ns"][0] == 1692846887_000_000_000
    assert len(out["x"]) == len(out["t_ns"]) and (np.diff(out["t_ns"]) >= 0).all()
    bad = tmp_path / "bad"; bad.mkdir()
    np.save(bad / "1.5.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        READERS["npy_folder"](str(bad))


def test_radar_detect_finds_the_moving_cluster_and_ignores_static_points(tmp_path):
    from sensync.detect import detect_scans
    from sensync.registry import READERS
    truth = _write_scans(tmp_path / "r")
    tb = READERS["npy_folder"](str(tmp_path / "r"))
    t, c, n = detect_scans(tb["t_ns"], np.column_stack([tb["x"], tb["y"], tb["z"]]))
    assert 0.55 < len(t) / 240 < 0.75  # 2 of 3 scans contain the target
    idx = np.round((t - t[0] + (t[0] - 1692846887_000_000_000)) / 1e9 * 15.0).astype(int)
    assert np.median(np.linalg.norm(c - truth[idx], axis=1)) < 0.3


def test_linear_time_align_recovers_offset_between_metric_streams(tmp_path):
    from sensync import TimeAlignStage
    from sensync.registry import DRIVERS
    from sensync.schema import Recording
    from sensync.sim import make_trajectory
    traj = make_trajectory(60.0, seed=3, center=(0.0, 0.0, 20.0), accel_sigma=3.0)
    rng = np.random.default_rng(0)
    recs = {}
    for sid, hz, off in (("gt", 5.0, 0.0), ("radar", 15.0, 0.35)):
        t = np.arange(0, 58.0, 1 / hz)
        p = traj(t) + rng.normal(0, 0.05, (len(t), 3))
        drv = "position_3d" if sid == "gt" else "radar_4d"
        recs[sid] = DRIVERS[drv]().ingest({"t": (t + off) * 1e9 + 1e15, "x": p[:, 0], "y": p[:, 1], "z": p[:, 2]},
                                          {"id": sid, "columns": {"t": "t", "x": "x", "y": "y", "z": "z"}, "time_unit": "ns"})
    rec = Recording("x", recs, reference="gt")
    TimeAlignStage(reference="gt", signal="linear").run(rec)
    s = rec.streams["radar"]
    assert s.clock.status == "ok" and abs(s.clock.offset_s - 0.35) < 0.03


def test_fov_estimate_and_in_fov():
    from sensync.detect import estimate_fov, in_fov
    rng = np.random.default_rng(0)
    az, el, r = rng.uniform(-40, 40, 4000), rng.uniform(-18, 12, 4000), rng.uniform(2, 18, 4000)
    p = np.column_stack([r * np.cos(np.radians(el)) * np.sin(np.radians(az)), -r * np.sin(np.radians(el)),
                         r * np.cos(np.radians(el)) * np.cos(np.radians(az))])
    fov = estimate_fov(p)
    assert abs(fov["el"][1] - 12) < 1.0 and abs(fov["az"][0] + 40) < 2.0 and 17 < fov["range"] < 18.5
    above = np.array([[0.0, -10.0, 8.0]])            # elevation ~51 deg: cannot be seen
    ahead = np.array([[0.0, 0.0, 8.0]])
    assert not in_fov(fov, above)[0] and in_fov(fov, ahead)[0]


def test_block_static_map_keeps_a_slow_target_that_global_map_erases():
    from sensync.detect import detect_scans
    rng = np.random.default_rng(1)
    wall = np.array([[x, 0.0, 6.0] for x in np.arange(-3, 3, 0.25)])
    n = 400
    t, pts = [], []
    for i in range(n):
        # the target hovers in one place during blocks 3-4 (20 % of the scans), else flies around elsewhere
        tgt = np.array([2.0, 0.5, 9.0]) if 120 <= i < 200 else np.array([-2 + 4 * (i / n), 0.0, 8 + 3 * np.sin(i / 20)])
        cloud = tgt + rng.normal(0, 0.1, (6, 3))
        pts.append(np.vstack([wall, cloud])); t.append(np.full(len(wall) + 6, i * 66_000_000, np.int64))
    t, xyz = np.concatenate(t), np.concatenate(pts)
    hov = lambda d: ((d[0] // 66_000_000 >= 120) & (d[0] // 66_000_000 < 200)).sum()
    tg, cg, _ = detect_scans(t, xyz, static="global", persist=0.08)
    tb, cb, _ = detect_scans(t, xyz, static="blocks")
    assert hov((tb,)) > hov((tg,)) + 40               # the hover is mostly gone with the global map, kept with blocks
    assert len(tb) > 0.7 * n


def test_estimate_lag_recovers_a_clock_lag_with_unknown_rotation():
    from sensync.detect import estimate_lag
    rng = np.random.default_rng(2)
    tt = np.arange(0, 120, 0.2)
    ref = np.column_stack([10 * np.sin(tt / 9), 8 * np.cos(tt / 7), 3 * np.sin(tt / 4)])
    a = np.radians(40); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    td = np.arange(0, 118, 1 / 15)
    lag = 1.3                                         # detection stamp = reference time + lag
    refd = np.column_stack([np.interp(td - lag, tt, ref[:, k]) for k in range(3)])
    det = refd @ R.T + 2.0 + rng.normal(0, 0.1, (len(td), 3))
    out = estimate_lag(td, det, tt, ref, lags=np.arange(-3, 3.01, 0.1))
    assert abs(out["lag_s"] - lag) < 0.15


def test_radar_point_age_gives_the_lag_of_an_accumulating_cloud_and_dedupe_drops_repeats():
    from sensync.detect import age_corrected_times, detect_scans
    rng = np.random.default_rng(4)
    wall = np.array([[x, 0.0, 6.0] for x in np.arange(-3, 3, 0.25)])
    born = {j: np.array([0.3 * (j / 10.0), 0.0, 9.0]) + rng.normal(0, 0.02, 3) for j in range(400)}
    t, pts = [], []
    for i in range(300):
        if i % 3 == 2:
            cloud = pts[-1][len(wall):]                       # a repeated scan: same content as the previous one
        else:
            cloud = np.array([born[j] for j in range(max(0, i - 20), i + 1)])   # points stay in the cloud for 2 s
        pts.append(np.vstack([wall, cloud])); t.append(np.full(len(wall) + len(cloud), i * 100_000_000, np.int64))
    t, xyz = np.concatenate(t), np.concatenate(pts)
    ta, ca, na, age = detect_scans(t, xyz, return_age=True)
    assert 0.8 < np.median(age[ta > 3e9]) < 1.2                # median point age ~ half the 2 s hold
    td, cd, nd, _ = detect_scans(t, xyz, return_age=True, dedupe=True)
    assert len(td) < 0.75 * len(ta)
    tc = age_corrected_times(ta / 1e9, age)
    assert np.all(np.diff(tc) >= 0) and np.median(ta / 1e9 - tc) > 0.5


def test_common_timeline_handles_one_dimensional_data_columns():
    from sensync.resample import common_timeline
    from sensync.schema import ClockModel, Pose, Recording, SensorType, TrackStream
    t = (np.arange(0, 5, 0.1) * 1e9).astype(np.int64)
    s = TrackStream(id="r", sensor_type=SensorType.RADAR, driver="position_3d", t_ns=t, data={"xyz": np.zeros((len(t), 3)), "n_pts": np.arange(len(t), dtype=float)},
                    pose=Pose(), clock=ClockModel(0.0, "ok"))
    out = common_timeline(Recording(id="x", streams={"r": s}, reference="r"), 10.0)
    assert out["r"]["n_pts"].shape[1] == 1
