"""Gap filling: interpolation vs smoothed track (labels only) vs smoothed track + other sensors.

Usage: PYTHONPATH=. python bench/track_gap.py [n_seeds] [label_every]
RGB boxes are labelled every `label_every` frames (100 = MM-UAV train); we fill the rest and compare to the noise-free
projection. Others sensors are time/space aligned by the real stages first (no truth leaks into the tracker).
Also reports calibration of the posterior std: fraction of errors (per axis) inside 1 and 2 std.
"""
import sys

import numpy as np

from sensync import TimeAlignStage
from sensync.labels import LabelFillStage, labels_from_track
from sensync.sim import build_recording, make_trajectory, simulate
from sensync.spatial import SpatialAlignStage
from sensync.track.stages import TrackFillStage

n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
every = int(sys.argv[2]) if len(sys.argv) > 2 else 100
accel = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
CASES = {
    "cubic interpolation": None,
    "track, labels only": [],
    "track, labels only, gate 3px": ([], 3.0),
    "track + ev1": ["ev1"],
    "track + ev1 + ir1": ["ev1", "ir1"],
}
err = {k: [] for k in CASES}
cov = {k: [] for k in CASES}
calib = {k: [[], []] for k in CASES}
for seed in range(n_seeds):
    sim = simulate(duration_s=60.0, seed=seed, traj=make_trajectory(60.0, seed=seed, accel_sigma=accel))
    base = build_recording(sim)
    TimeAlignStage().run(base)
    SpatialAlignStage().run(base)
    s = base.streams["rgb1"]
    for name, srcs in CASES.items():
        rec = build_recording(sim)
        rec.streams = base.streams
        rec.labels = {"rgb1": labels_from_track(s, every=every)}
        gt = len(rec.labels["rgb1"])
        if srcs is None:
            LabelFillStage(max_gap_s=1e9).run(rec)
            stage = None
        else:
            srcs, gate = srcs if isinstance(srcs, tuple) else (srcs, 1e9)
            stage = TrackFillStage("rgb1", sources=srcs, max_std_px=gate)
            stage.run(rec)
        lab = rec.labels["rgb1"]
        m = lab.source != "gt"
        truth = sim.true_box("rgb1", lab.t_ns[m] / 1e9)
        d = lab.xywh[m, :2] - truth[:, :2]
        err[name] += list(np.linalg.norm(d, axis=1))
        cov[name].append(m.sum() / (s.n - gt))
        if stage is not None and getattr(stage, "last", None):
            idx = stage.last[0]["idx"]
            sd = stage.last[0]["std"]
            pos = {int(t): i for i, t in enumerate(s.t_ns[idx])}
            sel = [pos[int(t)] for t in lab.t_ns[m]]
            dd = np.abs(d)
            calib[name][0] += list((dd <= sd[sel, None]).ravel())
            calib[name][1] += list((dd <= 2 * sd[sel, None]).ravel())
print(f"labels every {every} fr ({every/30:.1f} s), accel_sigma={accel}, {n_seeds} seeds x 60 s; centre error (px) at unlabelled RGB frames")
print(f"{'':>22s} {'coverage':>8s} {'median':>7s} {'p90':>7s} {'p99':>7s} {'max':>8s}   inside 1sd / 2sd (ideal 0.68 / 0.95)")
for k in CASES:
    e = np.array(err[k])
    c1, c2 = (np.mean(calib[k][0]), np.mean(calib[k][1])) if calib[k][0] else (np.nan, np.nan)
    print(f"{k:>22s} {np.mean(cov[k]):8.2f} {np.median(e):7.2f} {np.percentile(e,90):7.2f} {np.percentile(e,99):7.2f} {e.max():8.1f}   {c1:.2f} / {c2:.2f}")
