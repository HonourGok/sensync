"""Handoff: the target leaves the (narrow) event camera's field of view; do the other sensors keep the track,
and does the fused track say where it will re-appear?

Usage: PYTHONPATH=. python bench/handoff.py [n_seeds] [event_fx]
Event camera gets a long lens (default fx=1500 -> ~+-6 deg) so the target leaves it. Time and rotation come from the
real alignment stages (nothing from the simulator's truth). Reported:
  * fused LOS error (mrad) vs truth, overall and only while the event camera does NOT see the target
  * re-entry: for every return to the event FOV after >=0.5 s outside, the prediction of a track fused from RGB+IR ONLY (offline smoother: it sees
    RGB/IR samples after the moment too; not a causal real-time prediction) vs the first real measurement, in event pixels, and whether it fell
    inside a gate of 3 sigma + 3 px
  * ablation: same numbers if only the event camera is used (what a single sensor would have)
"""
import sys

import numpy as np

from sensync import TimeAlignStage
from sensync.schema import Intrinsics
from sensync.sim import build_recording, default_suite, make_trajectory, simulate
from sensync.sim.synthetic import T_START
from sensync.spatial import SpatialAlignStage
from sensync.track.fuse import FuseTracksStage

n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
fx = float(sys.argv[2]) if len(sys.argv) > 2 else 1500.0
all_err, out_err, reent, ratio = [], [], [], []
cov_err, none_err, none_std = [], [], []
n_out_frac, n_ev = [], []
for seed in range(n_seeds):
    specs = default_suite()
    specs["ev1"].intrinsics = Intrinsics(fx, fx, 173, 130, 346, 260)
    sim = simulate(duration_s=60.0, seed=seed, traj=make_trajectory(60.0, seed=seed, accel_sigma=8.0), specs=specs)
    rec = build_recording(sim)
    TimeAlignStage().run(rec)
    SpatialAlignStage().run(rec)
    if not all(rec.streams[k].pose is not None and rec.streams[k].clock.applied for k in ('ev1', 'rgb1', 'ir1')):
        print(f"seed {seed}: alignment rejected some stream -> skipped:", {k: (v.clock.status, v.pose is not None) for k, v in rec.streams.items()})
        continue
    FuseTracksStage().run(rec)
    F = rec.fused
    # truth: LOS of the true position in the reference (event) frame at fused node times
    t_true_rel = F.t_ns / 1e9 - T_START  # reference clock == true time offset by T_START (ref offset 0, no drift)
    ref = specs["ev1"]
    pos = sim.traj(t_true_rel)
    d_true = ref.pose.apply(pos); d_true /= np.linalg.norm(d_true, axis=1, keepdims=True)
    err = np.arccos(np.clip(np.sum(d_true * F.los, axis=1), -1, 1)) * 1e3
    seen_ev = F.seen_by["ev1"]
    ratio.append(err[~seen_ev] / F.std_mrad[~seen_ev]); print(f'seed {seed}: blind max {err[~seen_ev].max():.2f} mrad at t={((F.t_ns-F.t_ns[0])/1e9)[~seen_ev][err[~seen_ev].argmax()]:.1f}s')
    anyone = np.any([F.seen_by[k] for k in F.seen_by], axis=0)
    cov_err.append(err[~seen_ev & anyone]); none_err.append(err[~anyone]); none_std.append(F.std_mrad[~anyone])
    all_err.append(err); out_err.append(err[~seen_ev]); n_out_frac.append((~seen_ev).mean())
    # re-entry events
    ev = rec.streams["ev1"]
    te = ev.t_aligned_ns / 1e9
    # honest handoff prediction: fuse WITHOUT the event camera's own samples, then ask where that track falls in it
    FuseTracksStage(streams=['rgb1', 'ir1']).run(rec)
    F2 = rec.fused
    uv_pred, std_px, inside = F2.pixels_in(rec, "ev1")
    gaps = np.where(np.diff(te) >= 0.5)[0]
    for g in gaps:
        t_back = te[g + 1]
        k = np.searchsorted(F2.t_ns / 1e9, t_back) - 1
        if k < 0 or k >= len(F2.t_ns):
            continue
        meas = ev.data["uv"][g + 1]
        e = float(np.linalg.norm(uv_pred[k] - meas))
        reent.append((e, std_px[k], e <= 3 * std_px[k] + 3.0, te[g + 1] - te[g]))
    n_ev.append(len(gaps))
A = np.concatenate(all_err); O = np.concatenate(out_err) if out_err else np.array([])
print(f"event fx={fx:.0f}px (+-{np.degrees(np.arctan(173/fx)):.1f} deg), {len(n_out_frac)} runs x 60 s")
print(f"event camera does not see the target {100*np.mean(n_out_frac):.0f}% of the time")
print(f"fused LOS error (mrad)   all: median {np.median(A):.2f}, p99 {np.percentile(A,99):.2f}  | event-blind: median {np.median(O):.2f}, p99 {np.percentile(O,99):.2f}, max {O.max():.2f}")
C = np.concatenate(cov_err); N_ = np.concatenate(none_err); NS = np.concatenate(none_std)
print(f"event blind but another sensor sees: {len(C)} nodes, error median {np.median(C):.2f} / p99 {np.percentile(C,99):.2f} / max {C.max():.2f} mrad")
print(f"NOBODY sees the target: {len(N_)} nodes ({100*len(N_)/len(np.concatenate(all_err)):.1f}%), error median {np.median(N_) if len(N_) else 0:.1f} / max {N_.max() if len(N_) else 0:.1f} mrad, claimed std mean {NS.mean() if len(NS) else 0:.1f}")
print(f"calibration while blind: median error/std = {np.median(np.concatenate(ratio)):.2f} (ideal ~1.2 for a 2-axis error), p90 {np.percentile(np.concatenate(ratio),90):.2f}")
if reent:
    R = np.array(reent)
    print(f"re-entries after >=0.5 s outside: {len(R)}; gaps median {np.median(R[:,3]):.1f} s")
    print(f"  prediction error vs first real measurement (event px): median {np.median(R[:,0]):.1f}, p90 {np.percentile(R[:,0],90):.1f}, max {R[:,0].max():.1f}; "
          f"claimed std median {np.median(R[:,1]):.1f}; inside gate {100*np.mean(R[:,2]):.0f}%")
