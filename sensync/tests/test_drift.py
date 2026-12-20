import numpy as np
import pytest

from bench.stress import build_case
from sensync import TimeAlignStage
from sensync.align.xcorr import dedrift, fit_drift
from sensync.schema import ClockModel


def _edge_err_ms(sim, rec, sid):
    s = rec.streams[sid]; A, B = sim.specs[rec.reference].time_model, sim.specs[sid].time_model
    e = (s.t_aligned_ns / 1e9 - A.to_sensor(B.to_true(s.t_ns / 1e9))) * 1e3
    k = len(e) // 10
    return max(abs(np.median(e[:k])), abs(np.median(e[-k:])))


@pytest.fixture(scope="module")
def drift_run():
    sim, rec = build_case("drift", 0)
    TimeAlignStage().run(rec)
    return sim, rec


def test_drift_is_found_and_applied_on_the_cameras(drift_run):
    sim, rec = drift_run
    for sid, true_ppm in (("rgb1", 1000.0), ("ir1", -1000.0)):
        e = rec.streams[sid].meta["time_estimate"]
        assert e.status == "ok" and e.drift_applied and abs(e.drift_ppm - true_ppm) < 400
        assert rec.streams[sid].clock.drift == pytest.approx(e.drift_ppm * 1e-6)
        assert _edge_err_ms(sim, rec, sid) < 15.0          # without drift handling this is ~30 ms at the ends


def test_no_drift_is_not_invented():
    for seed in (0, 1, 2):
        sim, rec = build_case("maneuver", seed)
        TimeAlignStage().run(rec)
        for sid in ("rgb1", "ir1"):
            assert not rec.streams[sid].meta["time_estimate"].drift_applied and rec.streams[sid].clock.drift == 0.0


def test_estimate_drift_false_keeps_the_constant_offset_model():
    sim, rec = build_case("drift", 0)
    TimeAlignStage(estimate_drift=False).run(rec)
    assert rec.streams["rgb1"].clock.drift == 0.0


def test_clock_align_is_exact_without_drift_and_linear_with_it():
    t = np.array([0, 10_000_000_000, 60_000_000_000], dtype=np.int64)
    assert np.array_equal(ClockModel(0.5, "ok").align_ns(t), t - 500_000_000)
    c = ClockModel(0.5, "ok", drift=1e-3, t_ref_ns=10_000_000_000)
    assert np.array_equal(c.align_ns(t), [10_000_000 + (-500_000_000), 10_000_000_000 - 500_000_000, 60_000_000_000 - 500_000_000 - 50_000_000])
    assert np.array_equal(ClockModel(0.5, "weak", drift=1e-3).align_ns(t), t)   # not applied -> untouched


def test_fit_drift_rules():
    tc = np.linspace(4, 56, 8); lags = 0.3 + 1e-3 * (tc - 30) + np.random.default_rng(0).normal(0, 0.002, 8)
    d = fit_drift(tc, lags)
    assert d["drift_applied"] and abs(d["drift"] - 1e-3) < 2e-4
    assert not fit_drift(tc, 0.3 + 0 * tc + np.random.default_rng(1).normal(0, 0.01, 8))["drift_applied"]   # noise: not significant
    assert not fit_drift(tc, 0.3 + 5e-3 * (tc - 30))["drift_applied"]                                    # > 2000 ppm: implausible


def test_dedrift_undoes_a_drift():
    dt = 0.01; t = np.arange(0, 60, dt); f = lambda x: np.sin(2 * np.pi * x / 7)
    d = 1e-3; tref = 30.0
    SB = f(t * (1 - d) + d * tref)                      # signal seen with a clock that has drifted
    out = dedrift(SB, d, tref, dt); m = np.isfinite(out)
    assert np.max(np.abs(out[m] - f(t[m]))) < 5e-3
    assert np.isnan(out).any()


def _drift_manifest(tmp_path, extra):
    t = np.arange(0, 10, 0.1)
    np.savetxt(tmp_path / "a.csv", np.c_[t, np.zeros_like(t), np.zeros_like(t), 100 + 0 * t], delimiter=",", header="t,x,y,z", comments="")
    (tmp_path / "m.yaml").write_text("recording: r\nstreams:\n  - {id: a, reader: csv, path: a.csv, driver: position_3d, time_unit: s, "
                                    "columns: {t: t, x: x, y: y, z: z}, " + extra + "}\n")
    from sensync.manifest import load_manifest
    return load_manifest(tmp_path / "m.yaml")


def test_manifest_export_reload_roundtrip_keeps_the_drift_and_the_aligned_times(tmp_path):
    from sensync.export import write_canonical
    from sensync.manifest import load_manifest
    rec = _drift_manifest(tmp_path, "clock_offset_s: 0.25, clock_drift_ppm: 400, clock_t_ref_ns: 5000000000")
    c = rec.streams["a"].clock
    assert c.status == "given" and c.drift == pytest.approx(4e-4) and c.t_ref_ns == 5_000_000_000
    out = write_canonical(rec, tmp_path / "out")
    back = load_manifest(out)
    assert back.streams["a"].clock.drift == pytest.approx(4e-4) and back.streams["a"].clock.t_ref_ns == 5_000_000_000
    assert np.array_equal(back.streams["a"].t_aligned_ns, rec.streams["a"].t_aligned_ns)


def test_manifest_drift_without_offset_is_an_error_not_silently_dropped(tmp_path):
    with pytest.raises(ValueError, match="clock_offset_s"):
        _drift_manifest(tmp_path, "clock_drift_ppm: 400")


def test_align_ns_keeps_integer_precision_at_epoch_scale():
    t = np.array([1_700_000_000_000_000_001, 1_700_000_000_000_000_002], dtype=np.int64)       # 1 ns apart, ~1.7e18
    out = ClockModel(0.0, "ok", drift=1e-6, t_ref_ns=1_700_000_000_000_000_000).align_ns(t)
    assert out[1] - out[0] == 1 and out[0] == t[0]


def test_estimate_drift_false_means_no_drift_anywhere():
    sim, rec = build_case("drift", 0)
    TimeAlignStage(estimate_drift=False).run(rec)
    for sid in ("rgb1", "ir1"):
        assert rec.streams[sid].meta["time_estimate"].drift_applied is False and rec.streams[sid].clock.drift == 0.0


def test_linear_map_method_also_finds_and_applies_drift():
    sim, rec = build_case("drift", 0)
    TimeAlignStage(method="linear_map").run(rec)
    e = rec.streams["rgb1"].meta["time_estimate"]
    assert e.status == "ok" and e.drift_applied and abs(e.drift_ppm - 1000) < 400
    assert _edge_err_ms(sim, rec, "rgb1") < 15.0


def test_drift_threshold_looks_at_the_time_span_not_the_count_of_valid_samples():
    tc = np.linspace(3.75, 56.25, 8) ; lags = 0.3 + 1e-3 * (tc - 30)           # blocks cover 60 s even if many samples inside are NaN
    assert fit_drift(tc, lags)["drift_applied"]
