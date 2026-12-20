"""Inject known time offsets into synthetic multi-sensor data, recover them, print the error table.

Usage:  python examples/offset_recovery.py [n_seeds] [duration_s]
"""
import sys
import time

import numpy as np

from sensync import TimeAlignStage
from sensync.sim import build_recording, simulate

n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
duration = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0

errs = {}
status = {}
t_start = time.time()
for seed in range(n_seeds):
    sim = simulate(duration_s=duration, seed=seed)
    rec = build_recording(sim)
    t0 = rec.t0_ns
    TimeAlignStage().run(rec)
    for sid, s in rec.streams.items():
        if sid == rec.reference:
            continue
        est = s.meta["time_estimate"]
        t_abs = t0 / 1e9 + est.t_ref_s
        truth = sim.true_delay_s(sid, t_abs)
        errs.setdefault(sid, []).append((est.offset_s - truth) * 1e3)
        status.setdefault(sid, []).append(est.status)

print(f"{n_seeds} seeds x {duration:.0f}s, reference=ev1, {time.time() - t_start:.0f}s total")
print(f"{'stream':8s} {'truth_ms':>9s} {'median|err|':>12s} {'p90|err|':>10s} {'max|err|':>10s} {'weak':>6s}")
truth_ms = {"rgb1": 37.0, "ir1": -24.0, "rad1": 85.0}
for sid, e in errs.items():
    a = np.abs(e)
    print(f"{sid:8s} {truth_ms[sid]:9.1f} {np.median(a):11.2f}ms {np.percentile(a, 90):9.2f}ms {a.max():9.2f}ms "
          f"{status[sid].count('weak'):>4d}/{len(e)}")
