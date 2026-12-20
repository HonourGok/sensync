"""How wrong is an interpolated box, as a function of how sparse the GT labels are? (sentetik, 30 Hz RGB)

Usage: PYTHONPATH=. python bench/label_fill.py [n_seeds]
GT labels = the sim's *noisy* measured boxes (annotation noise included), truth = noise-free projection.
"""
import sys

import numpy as np

from sensync.labels import interp_boxes, labels_from_track
from sensync.sim import build_recording, make_trajectory, simulate

n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
EVERY = [3, 6, 15, 30, 100]  # 0.1 s .. 3.3 s at 30 Hz (MM-UAV train labels: every 100th frame)
PROFILES = {"hard manoeuvre": dict(accel_sigma=8.0), "gentle": dict(accel_sigma=2.0)}

for pname, kw in PROFILES.items():
    err = {(m, k): [] for m in ("linear", "pchip", "cubic") for k in EVERY}
    for seed in range(n_seeds):
        sim = simulate(duration_s=60.0, seed=seed, traj=make_trajectory(60.0, seed=seed, **kw))
        rec = build_recording(sim)
        s = rec.streams["rgb1"]
        t_s = s.t_ns / 1e9
        truth = sim.true_box("rgb1", t_s)
        for k in EVERY:
            lab = labels_from_track(s, every=k)
            for m in ("linear", "pchip", "cubic"):
                xywh, valid, bracket, nearest = interp_boxes(lab, 0, s.t_ns, m)
                held = valid & (nearest > 0)
                err[(m, k)] += list(np.linalg.norm(xywh[held, :2] - truth[held, :2], axis=1))
    print(f"\n{pname}: centre error (px) of interpolated RGB boxes (target ~{np.median(truth[:, 2]):.1f}x"
          f"{np.median(truth[:, 3]):.1f} px), {n_seeds} seeds x 60 s")
    print(f"{'label every':>14s} {'gap':>6s} | " + " | ".join(f"{m:>6s} med / p90" for m in ('linear', 'pchip', 'cubic')))
    for k in EVERY:
        cells = [f"{np.median(err[(m, k)]):6.2f} / {np.percentile(err[(m, k)], 90):6.2f}" for m in ("linear", "pchip", "cubic")]
        print(f"{k:>10d} fr {k / 30:5.1f}s | " + " | ".join(cells))
