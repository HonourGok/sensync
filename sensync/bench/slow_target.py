"""When can a time offset between a metric track (laser tracker, 5 Hz) and radar detections (15 Hz, detected in 30 % of scans,
0.3 m noise) be measured? Sweeps target speed. MMAUD V1 Mavic3/Mavic2 have median GT speed 0.8 / 0.3 m/s.
Usage: PYTHONPATH=. python bench/slow_target.py [n_seeds]"""
import sys

import numpy as np

from sensync import TimeAlignStage
from sensync.registry import DRIVERS
from sensync.schema import Recording
from sensync.sim import make_trajectory

n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
TRUE = 0.35
print(f"true radar-GT offset {TRUE} s; GT 5 Hz noise 0.05 m; radar 15 Hz, noise 0.3 m, detected in 30% of scans; 170 s")
print(f"{'accel sigma m/s2':>16s} {'median speed m/s':>17s} {'accepted':>9s} {'wrong (>0.1 s)':>15s} {'median |err| ms (accepted)':>27s}")
for accel in (0.15, 0.4, 1.0, 3.0, 8.0):
    acc = wrong = 0
    errs, speeds = [], []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        traj = make_trajectory(170.0, seed=seed, center=(0.0, 0.0, 12.0), accel_sigma=accel, accel_tau=1.5)
        tt = np.arange(0, 168.0, 1 / 15.0)
        sp = np.linalg.norm(np.diff(traj(tt), axis=0), axis=1) * 15
        speeds.append(np.median(sp))
        streams = {}
        for sid, hz, off, sg in (("gt", 5.0, 0.0, 0.05), ("radar", 15.0, TRUE, 0.3)):
            t = np.arange(0, 168.0, 1 / hz)
            p = traj(t) + rng.normal(0, sg, (len(t), 3))
            keep = np.ones(len(t), bool) if sid == "gt" else rng.random(len(t)) < 0.3
            t, p = t[keep], p[keep]
            drv = "position_3d" if sid == "gt" else "radar_4d"
            streams[sid] = DRIVERS[drv]().ingest({"t": (t + off) * 1e9 + 1e15, "x": p[:, 0], "y": p[:, 1], "z": p[:, 2]},
                                                 {"id": sid, "columns": {"t": "t", "x": "x", "y": "y", "z": "z"}, "time_unit": "ns"})
        rec = Recording("x", streams, reference="gt")
        TimeAlignStage(reference="gt", signal="linear").run(rec)
        c = rec.streams["radar"].clock
        if c.status == "ok":
            acc += 1
            e = abs(c.offset_s - TRUE)
            errs.append(e * 1e3)
            wrong += e > 0.1
    print(f"{accel:16.2f} {np.median(speeds):17.2f} {acc:>6d}/{n_seeds:<2d} {wrong:>12d}/{max(acc,1):<2d} {np.median(errs) if errs else float('nan'):27.0f}")
