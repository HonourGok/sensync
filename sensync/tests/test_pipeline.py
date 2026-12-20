import json

import numpy as np
import pytest
import yaml

from sensync import ClockModel, load_manifest
from sensync.cli import describe, main
from sensync.export import export_coco, export_mot, write_canonical
from sensync.labels import labels_from_track
from sensync.pipeline import run_recipe
from sensync.resample import common_timeline
from sensync.sim import build_recording, simulate, write_dataset

RECIPE = {
    "manifest": "manifest.yaml",
    "stages": [
        {"time_align": {}},
        {"spatial_align": {}},
        {"labels_from_tracks": {"streams": ["rgb1", "ir1"], "every": 15}},
        {"label_fill": {}},
        {"label_transfer": {"sources": ["rgb1", "ir1"], "targets": ["ev1"]}},
        {"export": {"format": "canonical", "out": "out"}},
    ],
}


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    d = tmp_path_factory.mktemp("e2e")
    sim = simulate(duration_s=30.0, seed=2)
    write_dataset(sim, d)
    (d / "recipe.yaml").write_text(yaml.safe_dump(RECIPE))
    rec = run_recipe(d / "recipe.yaml")
    return sim, d, rec


def test_recipe_runs_end_to_end_from_files(e2e):
    sim, d, rec = e2e
    assert (d / "out" / "manifest.yaml").exists() and (d / "out" / "report.json").exists()
    assert {r["stage"] for r in rec.report} >= {"time_align", "spatial_align", "label_fill", "label_transfer"}
    lab = rec.labels["ev1"]
    truth = sim.true_box("ev1", lab.t_ns / 1e9)
    assert np.median(np.linalg.norm(lab.xywh[:, :2] - truth[:, :2], axis=1)) < 1.0
    assert (lab.source == "transferred").all()


def test_canonical_output_reloads_with_clock_pose_and_labels_intact(e2e):
    _, d, rec = e2e
    back = load_manifest(d / "out" / "manifest.yaml")
    assert back.reference == rec.reference
    for sid, s in rec.streams.items():
        b = back.streams[sid]
        assert np.array_equal(b.t_ns, s.t_ns)  # recorded times never rewritten
        assert b.clock.applied == s.clock.applied
        assert np.array_equal(b.t_aligned_ns, s.t_aligned_ns)
        assert (b.pose is None) == (s.pose is None)
        if s.pose is not None:
            assert np.allclose(b.pose.R, s.pose.R)
        if sid in rec.labels:
            assert np.allclose(back.labels[sid].xywh, rec.labels[sid].xywh, atol=1e-5)
            assert np.array_equal(back.labels[sid].source, rec.labels[sid].source)
    assert json.loads((d / "out" / "report.json").read_text())["report"]


def test_rerunning_the_recipe_on_canonical_output_keeps_given_clocks_and_poses(e2e):
    """Offsets / poses stored in a manifest are the user's (or an earlier run's) decision: later stages must
    not re-estimate and overwrite them."""
    _, d, _ = e2e
    back = load_manifest(d / "out" / "manifest.yaml")
    before = {sid: (s.clock.status, s.clock.offset_s, None if s.pose is None else s.pose.R.copy())
              for sid, s in back.streams.items()}
    from sensync import STAGES
    for name in ("time_align", "spatial_align"):
        STAGES[name]().run(back)
    for sid, s in back.streams.items():
        st, off, R = before[sid]
        assert (s.clock.status, s.clock.offset_s) == (st, off), sid
        assert (s.pose is None) == (R is None)
        if R is not None:
            assert np.array_equal(s.pose.R, R)
    assert not back.report  # nothing was re-estimated


def test_mot_and_coco_exports_parse(e2e, tmp_path):
    _, _, rec = e2e
    lab, s = rec.labels["rgb1"], rec.streams["rgb1"]
    export_mot(lab, s, tmp_path / "m.txt")
    rows = [r.split(",") for r in (tmp_path / "m.txt").read_text().splitlines()]
    assert len(rows) == len(lab) and all(len(r) == 10 for r in rows)
    assert [int(r[0]) for r in rows] == sorted(int(r[0]) for r in rows) and int(rows[0][0]) >= 1
    cx, cy, w, h = lab.xywh[np.argsort(np.searchsorted(s.t_ns, lab.t_ns), kind="stable")[0]]
    assert float(rows[0][2]) == pytest.approx(cx - w / 2, abs=1e-3)
    export_coco(lab, s, tmp_path / "c.json", min_confidence=0.5)
    coco = json.loads((tmp_path / "c.json").read_text())
    assert len(coco["annotations"]) == int((lab.confidence >= 0.5).sum())
    assert {a["image_id"] for a in coco["annotations"]} <= {i["id"] for i in coco["images"]}


def test_common_timeline_tracks_the_true_target_position():
    sim = simulate(duration_s=30.0, seed=1)
    rec = build_recording(sim)
    for sid, s in rec.streams.items():
        s.clock = ClockModel(0.0, "reference") if sid == sim.reference else ClockModel(sim.true_delay_s(sid, 25.0), "ok")
    tl = common_timeline(rec, rate_hz=50.0, max_gap_s=0.2)
    t_ref_s = tl["t_ns"] / 1e9
    truth = sim.true_box("rgb1", sim.specs["rgb1"].time_model.to_sensor(sim.specs["ev1"].time_model.to_true(t_ref_s)))
    uv = tl["rgb1"]["uv"]
    ok = np.isfinite(uv).all(axis=1)
    assert ok.mean() > 0.8
    assert np.median(np.linalg.norm(uv[ok] - truth[ok, :2], axis=1)) < 1.5
    # a stream whose clock is not applied is left out, loudly
    rec.streams["ir1"].clock = ClockModel(0.0, "weak")
    tl2 = common_timeline(rec, rate_hz=50.0)
    assert "ir1" not in tl2 and any("'ir1' left out" in w for w in rec.warnings)


def test_cli_inspect_and_error_codes(e2e, capsys, tmp_path):
    _, d, _ = e2e
    assert main(["inspect", str(d / "manifest.yaml")]) == 0
    out = capsys.readouterr().out
    assert "ev1" in out and "rad1" in out and "clock=unknown" in out
    (tmp_path / "bad.yaml").write_text("streams: [{id: a, driver: nope, reader: csv, path: x.csv}]")
    assert main(["inspect", str(tmp_path / "bad.yaml")]) == 2
    assert main(["inspect", str(tmp_path / "missing.yaml")]) == 2


def test_recipe_typos_fail_loudly(tmp_path):
    (tmp_path / "m.yaml").write_text("streams: []")
    (tmp_path / "r.yaml").write_text("manifest: m.yaml\nstage: []\n")
    with pytest.raises(ValueError, match="unknown key"):
        run_recipe(tmp_path / "r.yaml")
