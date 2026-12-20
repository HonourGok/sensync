"""Rotation recovery and RGB/IR -> event label transfer on synthetic flights.

Usage: PYTHONPATH=. python bench/spatial_transfer.py [n_seeds]
Measures: (1) rotation error of spatial_align vs the simulator's true rotation (per stream),
(2) pixel error of boxes transferred onto the event camera vs the noise-free projection, for dense GT labels
and for sparse (every 15 frames = 0.5 s) GT labels filled by label_fill.
"""
import sys
from collections import defaultdict

import numpy as np

from sensync import TimeAlignStage
from sensync.labels import LabelFillStage, labels_from_track
from sensync.sim import build_recording, simulate
from sensync.spatial import LabelTransferStage, SpatialAlignStage, rotation_error_deg

n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
rot = defaultdict(list)
st = defaultdict(list)
res = defaultdict(list)
for seed in range(n_seeds):
    sim = simulate(duration_s=30.0, seed=seed)
    rec = build_recording(sim)
    TimeAlignStage().run(rec)
    SpatialAlignStage().run(rec)
    for sid in ("rgb1", "ir1", "rad1"):
        e = rec.streams[sid].meta.get("spatial_estimate")
        if e:
            st[sid].append(e["status"])
        if rec.streams[sid].pose is not None:
            rot[sid].append(rotation_error_deg(rec.streams[sid].pose.R, sim.true_rotation(sid)))
    for label_mode, every in (("dense GT", 1), ("GT every 15 fr + fill", 15)):
        r2 = build_recording(sim)
        r2.streams = rec.streams  # reuse aligned streams (clock + pose)
        r2.labels = {}
        for sid in ("rgb1", "ir1"):
            r2.labels[sid] = labels_from_track(r2.streams[sid], every=every)
        if every > 1:
            LabelFillStage().run(r2)
        r2.labels.pop("ev1", None)
        LabelTransferStage(sources=["rgb1", "ir1"], targets=["ev1"]).run(r2)
        lab = r2.labels.get("ev1")
        if lab is None:
            continue
        T = r2.streams["ev1"]
        truth = sim.true_box("ev1", lab.t_ns / 1e9)
        res[label_mode] += list(np.linalg.norm(lab.xywh[:, :2] - truth[:, :2], axis=1))
        res[label_mode + " |size err|"] += list(np.abs(lab.xywh[:, 2] - truth[:, 2]))
        res[label_mode + " coverage"].append(len(lab) / T.n)

print(f"{n_seeds} seeds, 30 s, reference = event camera")
print("\nrotation error of spatial_align vs truth (deg):")
for sid in ("rgb1", "ir1", "rad1"):
    if rot[sid]:
        a = np.array(rot[sid])
        print(f"  {sid}: applied {len(a)}/{n_seeds}  median {np.median(a):.3f}  max {a.max():.3f}   statuses {st[sid]}")
    else:
        print(f"  {sid}: never applied   statuses {st[sid]}")
print("\nboxes transferred onto the event camera (event pixels; event target is ~%.1f px wide):" % np.median(
    sim.true_box('ev1', np.array([T.t_ns[0] / 1e9]))[:, 2]))
for m in ("dense GT", "GT every 15 fr + fill"):
    if res[m]:
        c, s = np.array(res[m]), np.array(res[m + " |size err|"])
        print(f"  {m:24s} centre err median {np.median(c):.2f} px  p90 {np.percentile(c, 90):.2f} px | "
              f"width err median {np.median(s):.2f} px | coverage of event timestamps {100 * np.mean(res[m + ' coverage']):.0f}%")
