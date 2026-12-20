import numpy as np
import pytest
import yaml

from sensync import DRIVERS, load_manifest
from sensync.sim import build_recording, simulate, write_dataset


def _manifest(tmp_path, streams, **top):
    (tmp_path / "m.yaml").write_text(yaml.safe_dump({"streams": streams, **top}))
    return tmp_path / "m.yaml"


def test_manifest_roundtrip_matches_in_memory(tmp_path):
    sim = simulate(duration_s=8.0, seed=3)
    rec_disk = load_manifest(write_dataset(sim, tmp_path))
    rec_mem = build_recording(sim)
    assert set(rec_disk.streams) == {"ev1", "rgb1", "ir1", "rad1"}
    assert rec_disk.reference == "ev1"
    for sid in rec_disk.streams:
        a, b = rec_disk.streams[sid], rec_mem.streams[sid]
        assert np.array_equal(a.t_ns, b.t_ns)
        for k in b.data:
            assert np.allclose(a.data[k], b.data[k])
    assert rec_disk.streams["rgb1"].meta["intrinsics_known"] is True
    assert rec_disk.streams["rgb1"].meta["extrinsics_known"] is False


def test_csv_with_ms_time_unit_and_awkward_header_names(tmp_path):
    # header names with spaces/parentheses must be usable verbatim in `columns`
    (tmp_path / "r.csv").write_text("time (ms),pos x,pos y\n1000.5,10,20\n1033.5,11,21\n1066.5,12,22\n")
    p = _manifest(tmp_path, [{
        "id": "c1", "driver": "rgb_camera", "reader": "csv", "path": "r.csv", "time_unit": "ms",
        "columns": {"t": "time (ms)", "u": "pos x", "v": "pos y"}, "resolution": [640, 480]}])
    rec = load_manifest(p)
    s = rec.streams["c1"]
    assert s.t_ns.tolist() == [1_000_500_000, 1_033_500_000, 1_066_500_000]
    assert s.data["uv"].tolist() == [[10, 20], [11, 21], [12, 22]]
    assert s.meta["intrinsics_known"] is False  # flagged, not silently assumed
    assert any("intrinsics unknown" in w for w in rec.warnings)


def test_csv_integer_nanosecond_timestamps_keep_full_precision(tmp_path):
    big = 1_700_000_000_123_456_789  # does not fit in float64 exactly
    (tmp_path / "r.csv").write_text(f"t_ns,u,v\n{big},1,1\n{big + 1},2,2\n")
    rec = load_manifest(_manifest(tmp_path, [{"id": "c", "driver": "event_camera", "reader": "csv", "path": "r.csv"}]))
    assert rec.streams["c"].t_ns.tolist() == [big, big + 1]


def test_csv_missing_cells_are_dropped_not_turned_into_minus_one(tmp_path):
    (tmp_path / "r.csv").write_text("t_ns,u,v\n100,1,1\n,2,2\n300,,3\n400,4,4\n")
    rec = load_manifest(_manifest(tmp_path, [{"id": "c", "driver": "event_camera", "reader": "csv", "path": "r.csv"}]))
    assert rec.streams["c"].t_ns.tolist() == [100, 400]
    assert any("missing" in w for w in rec.warnings)


def test_unsorted_sorted_exact_duplicates_dropped_ties_with_different_values_kept(tmp_path):
    (tmp_path / "r.csv").write_text("t_ns,u,v\n300,3,3\n100,1,1\n200,2,2\n200,2,2\n200,9,9\n")
    rec = load_manifest(_manifest(tmp_path, [{"id": "c", "driver": "event_camera", "reader": "csv", "path": "r.csv"}]))
    s = rec.streams["c"]
    assert s.t_ns.tolist() == [100, 200, 200, 300]  # exact duplicate row dropped, the (200, 9, 9) sample kept
    assert s.data["uv"].tolist() == [[1, 1], [2, 2], [9, 9], [3, 3]]
    assert any("not sorted" in w for w in rec.warnings)
    assert any("exactly duplicated" in w for w in rec.warnings)
    assert any("share a timestamp" in w for w in rec.warnings)


def test_multi_point_radar_scan_keeps_every_point(tmp_path):
    (tmp_path / "r.csv").write_text("t_ns,x,y,z\n100,1,2,50\n100,3,4,60\n100,5,6,70\n200,1,2,51\n200,3,4,61\n")
    rec = load_manifest(_manifest(tmp_path, [{"id": "r", "driver": "radar_4d", "reader": "csv", "path": "r.csv"}]))
    assert rec.streams["r"].n == 5


def test_stream_without_valid_samples_fails_loudly(tmp_path):
    (tmp_path / "r.csv").write_text("t_ns,u,v\n,1,1\n,2,2\n")
    with pytest.raises(ValueError, match="stream 'c'.*no valid samples"):
        load_manifest(_manifest(tmp_path, [{"id": "c", "driver": "event_camera", "reader": "csv", "path": "r.csv"}]))


def test_bad_manifests_fail_loudly(tmp_path):
    (tmp_path / "r.csv").write_text("t_ns,u,v\n1,1,1\n")
    base = {"id": "c1", "reader": "csv", "path": "r.csv"}
    with pytest.raises(KeyError, match="available"):
        load_manifest(_manifest(tmp_path, [{**base, "driver": "lidar_9000"}]))
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(_manifest(tmp_path, [{**base, "driver": "rgb_camera"}] * 2))
    with pytest.raises(ValueError, match="reference"):
        load_manifest(_manifest(tmp_path, [{**base, "driver": "rgb_camera"}], reference="nope"))
    # typos must not be silently ignored (they used to be: wrong units, assumed intrinsics)
    with pytest.raises(ValueError, match="unknown key"):
        load_manifest(_manifest(tmp_path, [{**base, "driver": "rgb_camera", "time_units": "ms"}]))
    with pytest.raises(ValueError, match="unknown key"):
        load_manifest(_manifest(tmp_path, [{**base, "driver": "rgb_camera"}], referense="c1"))


def test_registry_refuses_silent_overwrite():
    with pytest.raises(ValueError, match="already registered"):

        @DRIVERS.register("rgb_camera")
        class Impostor:  # noqa: D401
            pass
