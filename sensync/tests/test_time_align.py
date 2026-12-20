"""Alignment tests. The two properties that matter, in this order:

  1. never be confidently wrong: status 'ok' must imply |error| < TOL (the gate's whole job)
  2. be right when the motion allows it

Numbers come from bench/stress.py (see README). Tolerances are bounds on THIS simulation, not guarantees.
"""
import numpy as np
import pytest

from bench.stress import build_case
from sensync import TimeAlignStage

TOL_MS = 33.0


def _err_ms(sim, rec, sid, t0):
    e = rec.streams[sid].meta["time_estimate"]
    return (e.offset_s - sim.true_delay_s(sid, t0 / 1e9 + e.t_ref_s)) * 1e3


def _run(scenario, seed):
    sim, rec = build_case(scenario, seed)
    t0 = rec.t0_ns
    TimeAlignStage().run(rec)
    return sim, rec, t0


def _never_confidently_wrong(scenario, seed):
    sim, rec, t0 = _run(scenario, seed)
    for sid in ("rgb1", "ir1", "rad1"):
        est = rec.streams[sid].meta["time_estimate"]
        if est.status == "ok":
            assert abs(_err_ms(sim, rec, sid, t0)) < TOL_MS, f"{scenario}/{seed}/{sid}: confidently wrong"
    return sim, rec, t0


@pytest.fixture(scope="module")
def maneuver_runs():
    return [_run("maneuver", s) for s in (0, 1, 2)]


def test_cameras_recovered_when_target_manoeuvres(maneuver_runs):
    for sim, rec, t0 in maneuver_runs:
        for sid in ("rgb1", "ir1"):
            assert rec.streams[sid].meta["time_estimate"].status == "ok"
            assert abs(_err_ms(sim, rec, sid, t0)) < 8.0


def test_radar_is_gated_never_confidently_wrong(maneuver_runs):
    for sim, rec, t0 in maneuver_runs:
        est = rec.streams["rad1"].meta["time_estimate"]
        if est.status == "ok":
            assert abs(_err_ms(sim, rec, "rad1", t0)) < TOL_MS


def test_aligned_timestamps_match_the_true_clock_mapping(maneuver_runs):
    """Aligned B timestamps vs the exact reference-clock time of the same instants (from the sim's clock models)."""
    sim, rec, _ = maneuver_runs[0]
    A, B = sim.specs["ev1"].time_model, sim.specs["rgb1"].time_model
    s = rec.streams["rgb1"]
    expected_ref_s = A.to_sensor(B.to_true(s.t_ns / 1e9))
    err_ms = np.abs(s.t_aligned_ns / 1e9 - expected_ref_s) * 1e3
    assert np.median(err_ms) < 8.0
    ref = rec.streams[rec.reference]
    assert np.array_equal(ref.t_aligned_ns, ref.t_ns)


def test_report_rows_exist_for_every_non_reference_stream(maneuver_runs):
    _, rec, _ = maneuver_runs[0]
    assert {r["stream_id"] for r in rec.report} == {"rgb1", "ir1", "rad1"}


@pytest.mark.parametrize("scenario", ["big_offset", "epoch_mismatch"])
def test_offsets_far_beyond_old_search_window_and_unrelated_clocks(scenario):
    """0.7-2.5 s offsets and clocks that differ by an hour used to give a wrong answer / no answer at all."""
    sim, rec, t0 = _run(scenario, 0)
    for sid in ("rgb1", "ir1"):
        assert rec.streams[sid].meta["time_estimate"].status == "ok"
        assert abs(_err_ms(sim, rec, sid, t0)) < 8.0
    _never_confidently_wrong(scenario, 1)


@pytest.mark.parametrize("scenario,seed", [
    ("const_vel", 0), ("const_vel", 1), ("radial_approach", 0), ("radial_approach", 1), ("gentle", 0), ("gentle", 1),
])
def test_weakly_observable_motion_is_never_confidently_wrong(scenario, seed):
    """Constant-velocity / radial / gentle flight used to be 'ok' with 100-600 ms errors."""
    _never_confidently_wrong(scenario, seed)


def test_hovering_target_is_weak_and_left_uncorrected():
    sim, rec, t0 = _run("hover", 0)
    for sid in ("rgb1", "ir1", "rad1"):
        s = rec.streams[sid]
        assert s.meta["time_estimate"].status == "weak"
        assert np.array_equal(s.t_aligned_ns, s.t_ns)
    assert any("not reliable" in w for w in rec.warnings)


def test_unknown_intrinsics_still_aligned_or_flagged():
    _never_confidently_wrong("unknown_intrinsics", 0)


def test_single_stream_does_not_crash():
    sim, rec = build_case("maneuver", 0)
    only = type(rec)(id="x", streams={"ev1": rec.streams["ev1"]}, reference="ev1")
    TimeAlignStage().run(only)
    assert any("at least two" in w for w in only.warnings)


def test_linear_map_method_matches_pearson_and_is_never_confidently_wrong():
    for seed in (0, 1):
        sim, rec = build_case("maneuver", seed)
        t0 = rec.t0_ns
        TimeAlignStage(method="linear_map").run(rec)
        for sid in ("rgb1", "ir1", "rad1"):
            est = rec.streams[sid].meta["time_estimate"]
            if est.status == "ok":
                assert abs(_err_ms(sim, rec, sid, t0)) < TOL_MS, f"{seed}/{sid}"
        assert any(rec.streams[s].meta["time_estimate"].status == "ok" for s in ("rgb1", "ir1"))


def test_loop_closure_math_flags_a_100_ms_error_and_passes_consistent_clocks():
    from sensync.align.xcorr import loop_closure
    rng = np.random.default_rng(0)
    ok = flagged = 0
    for _ in range(400):
        sb, sc, sbc = 0.004, 0.005, 0.004
        ob, oc = rng.normal(0, sb), 0.05 + rng.normal(0, sc)                 # clocks B, C relative to the reference
        d_bc = (0.05 - 0.0) + rng.normal(0, sbc)                             # truth: C - B = 0.05
        _, z = loop_closure(ob, sb, d_bc, sbc, oc, sc); ok += abs(z) < 3
        _, z = loop_closure(ob, sb, d_bc + 0.1, sbc, oc, sc); flagged += abs(z) > 3   # one pair wrong by 100 ms
    assert ok / 400 >= 0.95 and flagged / 400 >= 0.99


def test_closure_stage_passes_on_consistent_sim_and_reports_residuals():
    sim, rec = build_case("maneuver", 0)
    TimeAlignStage(closure=True).run(rec)
    rows = [r for r in rec.report if r["stage"] == "time_align_closure"]
    assert rows and all(abs(r["z"]) < 3 for r in rows)
    assert rec.streams["rgb1"].clock.status == "ok" and rec.streams["ir1"].clock.status == "ok"


def test_closure_demotion_is_visible_in_the_report_not_only_in_the_clock():
    sim, rec = build_case("maneuver", 0)
    TimeAlignStage(closure=True, closure_z=0.0).run(rec)      # z=0 threshold: every triangle fails
    demoted = [sid for sid in ("rgb1", "ir1") if rec.streams[sid].clock.status == "weak"]
    assert demoted
    for sid in demoted:
        row = [r for r in rec.report if r.get("stage") == "time_align" and r["stream_id"] == sid][0]
        assert row["status"] == "weak" and "loop closure" in row["notes"]
