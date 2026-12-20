"""Several targets, narrow event lens (target leaves it), real alignment stages, causal association.

Usage: PYTHONPATH=. python bench/multi_target.py [n_seeds] [scenario ...]
Alignment (time + rotation) is estimated on an independent SINGLE-target calibration flight with the same sensors, then
copied to the multi-target recording (time/rotation estimation averages positions when two targets share a timestamp).
Scores (truth ids used only here):
  confirmed tracks vs targets; clutter assigned to a confirmed track;
  per target: ID switches (change of confirmed track id among its detections), majority-track share;
  RE-ENTRY: after >=0.5 s without any event-camera detection of target k, is its first event detection given the SAME id the
  target had before the gap? (counted separately for gaps in which another target was angularly close, <10 mrad)
"""
import sys
from collections import Counter

import os

import numpy as np

from sensync import TimeAlignStage
from sensync.schema import Intrinsics
from sensync.sim import build_recording, default_suite, make_trajectory, simulate
from sensync.sim.multi import build_recording_multi, simulate_multi
from sensync.sim.synthetic import T_START
from sensync.spatial import SpatialAlignStage
from sensync.track.mot import AssociateTracksStage

SCEN = {
    "2 apart": dict(centers=[(-45, 0, 180), (45, 0, 180)], accel=8.0, fa=0.6),
    "2 close": dict(centers=[(-12, 0, 180), (12, 0, 180)], accel=8.0, fa=0.6),
    "2 crossing": dict(centers=[(0, 0, 180), (0, 0, 182)], accel=8.0, fa=0.6),
    "3 + clutter": dict(centers=[(-30, 0, 170), (0, 8, 185), (30, -5, 200)], accel=8.0, fa=3.0),
}
n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
names = sys.argv[2:] or list(SCEN)
FX = 1500.0
for name in names:
    sc = SCEN[name]
    tot = Counter()
    sep_all, re_close, re_far = [], [], []
    sw_sep = []
    ran = 0
    for seed in range(n_seeds):
        specs = {k: v for k, v in default_suite().items() if k != "rad1"}
        specs["ev1"].intrinsics = Intrinsics(FX, FX, 173, 130, 346, 260)
        cal = simulate(duration_s=60.0, seed=900 + seed, traj=make_trajectory(60.0, seed=900 + seed), specs=default_suite() | {"ev1": specs["ev1"]})
        calrec = build_recording(cal)
        TimeAlignStage().run(calrec); SpatialAlignStage().run(calrec)
        if not all(calrec.streams[k].pose is not None and calrec.streams[k].clock.applied for k in specs):
            print(f"  [{name}] seed {seed}: calibration flight rejected -> skipped"); continue
        trajs = [make_trajectory(60.0, seed=10 * seed + i + 1, center=c, accel_sigma=sc["accel"]) for i, c in enumerate(sc["centers"])]
        sim = simulate_multi(trajs, 60.0, seed=seed, specs=specs, false_alarms_per_s=sc["fa"])
        rec = build_recording_multi(sim)
        for k in rec.streams:
            rec.streams[k].clock, rec.streams[k].pose = calrec.streams[k].clock, calrec.streams[k].pose
            rec.streams[k].meta["spatial_estimate"] = calrec.streams[k].meta.get("spatial_estimate", {})
        AssociateTracksStage(**eval(os.environ.get('STAGE_KW', '{}'))).run(rec)
        M = rec.mot
        ran += 1
        K = len(trajs)
        # pooled detections per true target, in time order
        ev = []
        for sid, S in rec.streams.items():
            for i in np.where(sim.gt[sid] >= 0)[0]:
                ev.append((S.t_aligned_ns[i] / 1e9, sid, int(sim.gt[sid][i]), int(M.assign[sid][i])))
        ev.sort()
        clutter = sum(int(((sim.gt[s] == -1) & (M.assign[s] >= 0)).sum()) for s in rec.streams)
        n_clutter = sum(int((sim.gt[s] == -1).sum()) for s in rec.streams)
        tot["confirmed"] += len(M.tracks); tot["targets"] += K; tot["clutter_assigned"] += clutter; tot["clutter"] += n_clutter
        # separation (truth, reference frame)
        tg = np.arange(ev[0][0], ev[-1][0], 0.05)
        L = [sim.true_los_ref(k, tg) for k in range(K)]
        sep = np.min([np.arccos(np.clip(np.sum(L[a] * L[b], axis=1), -1, 1)) * 1e3 for a in range(K) for b in range(a + 1, K)], axis=0)
        sep_all.append(sep)
        for k in range(K):
            ids = [e[3] for e in ev if e[2] == k and e[3] >= 0]
            tot["detections"] += len([e for e in ev if e[2] == k])
            tot["unassigned_dets"] += len([e for e in ev if e[2] == k and e[3] < 0])
            if not ids:
                continue
            tk = [e[0] for e in ev if e[2] == k and e[3] >= 0]
            chg = np.where(np.array(ids[1:]) != np.array(ids[:-1]))[0]
            tot["switches"] += len(chg)
            tk_arr, id_arr = np.array(tk), np.array(ids)
            bins = (tk_arr // 2.0).astype(int)
            maj = [Counter(id_arr[bins == b].tolist()).most_common(1)[0][0] for b in np.unique(bins) if (bins == b).sum() >= 5]
            tot["swaps"] += int(np.sum(np.array(maj[1:]) != np.array(maj[:-1])))
            sw_sep += [float(sep[min(np.searchsorted(tg, tk[c + 1]), len(tg) - 1)]) for c in chg]
            tot["majority"] += Counter(ids).most_common(1)[0][1]; tot["assigned"] += len(ids)
            # re-entries to the event camera
            evk = [(e[0], e[3]) for e in ev if e[2] == k and e[1] == "ev1"]
            allk = [(e[0], e[3]) for e in ev if e[2] == k and e[3] >= 0]
            for (t0, _), (t1, id1) in zip(evk[:-1], evk[1:]):
                if t1 - t0 < 0.5 or id1 < 0:
                    continue
                before = [i for (tt, i) in allk if tt <= t0 + 1e-9]
                if not before:
                    continue
                idk = before[-1]
                # was another target angularly close to this one at the moment of return?
                j = min(np.searchsorted(tg, t1), len(tg) - 1)
                close = False
                for o in range(K):
                    if o != k:
                        close |= np.arccos(np.clip(np.sum(L[k][j] * L[o][j]), -1, 1)) * 1e3 < 10.0
                (re_close if close else re_far).append(id1 == idk)
    if not ran:
        print(f"{name}: no usable run"); continue
    S = np.concatenate(sep_all)
    print(f"\n== {name}: {ran} runs x 60 s, {K} targets, event lens +-{np.degrees(np.arctan(173/FX)):.1f} deg ==")
    print(f"confirmed tracks {tot['confirmed']} for {tot['targets']} targets (ideal equal); clutter assigned to a confirmed track {tot['clutter_assigned']}/{tot['clutter']}")
    print(f"detections of real targets: {tot['detections']}, left unassigned {tot['unassigned_dets']} ({100*tot['unassigned_dets']/max(tot['detections'],1):.1f}%)")
    print(f"identity swaps (the track that mostly follows a target changes between 2 s windows): {tot['swaps']} over {tot['targets']} targets")
    print(f"detections given a non-majority id: {100-100*tot['majority']/max(tot['assigned'],1):.2f}%  (raw id changes in the pooled detection sequence: {tot['switches']})")
    print(f"closest approach per run: min {S.min():.1f} mrad, time under 10 mrad {100*np.mean(S<10):.1f}%")
    if sw_sep:
        sw = np.array(sw_sep)
        print(f"  raw id changes while targets <10 mrad apart: {int((sw<10).sum())}, otherwise {int((sw>=10).sum())} (time <10 mrad: {100*np.mean(S<10):.1f}%)")
    for lab, r in (("targets far apart", re_far), ("another target within 10 mrad", re_close)):
        if r:
            print(f"re-entry to event camera, {lab}: same id {sum(r)}/{len(r)} ({100*np.mean(r):.0f}%)")
