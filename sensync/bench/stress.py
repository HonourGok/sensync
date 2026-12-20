"""Stress benchmark for time alignment: does it get the offset right, and does it know when it can't?

Usage: PYTHONPATH=. python bench/stress.py LABEL [seeds=5] [scenario,scenario,...]
Writes bench/results_LABEL.json and prints a summary.

A result is WRONG if |error| > TOL_MS (one frame of a 30 Hz sensor). The number that matters most is
`false_ok`: runs the tool called 'ok' that were wrong. `no_result` = tool produced no estimate at all.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

TOL_MS = 33.0
DUR = 30.0
CAMERAS = {"rgb1", "ir1"}
SCENARIOS = ["maneuver", "gentle", "const_vel", "radial_approach", "big_offset", "epoch_mismatch",
             "unknown_intrinsics", "hover", "drift", "late_start"]


def _traj_const_vel(seed, radial=False):
    rng = np.random.default_rng(seed + 77)
    if radial:  # moving almost along the line of sight -> tiny angular motion
        v = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2), rng.uniform(5, 8)])
    else:
        v = np.array([rng.choice([-1, 1]) * rng.uniform(2, 5), rng.uniform(-1, 1), rng.uniform(-1, 1)])
    p0 = np.array([0.0, 0.0, 180.0]) - v * (DUR / 2)
    return lambda t: p0 + np.outer(np.asarray(t, dtype=float).reshape(-1), v)


def build_case(scenario, seed):
    from sensync.schema import Intrinsics
    from sensync.sim import build_recording, make_trajectory, simulate

    kw = {}
    if scenario == "gentle":
        kw["traj"] = make_trajectory(DUR, seed=seed, accel_sigma=1.0)
    elif scenario == "const_vel":
        kw["traj"] = _traj_const_vel(seed)
    elif scenario == "radial_approach":
        kw["traj"] = _traj_const_vel(seed, radial=True)
    elif scenario == "hover":
        kw["traj"] = lambda t: np.tile(np.array([5.0, 2.0, 180.0]), (np.size(t), 1))
    elif scenario == "big_offset":
        kw["offsets_ms"] = {"rgb1": 700.0, "ir1": -1200.0, "rad1": 2500.0}
    elif scenario == "epoch_mismatch":
        kw["offsets_ms"] = {"ir1": 3600e3, "rad1": -7e3}  # one clock +1 h, another -7 s
    if scenario == "drift":      # 60 s, clocks running fast/slow by up to 1000 ppm (30 ms/60 s -> +-30 ms at the ends)
        kw["drifts_ppm"] = {"rgb1": 1000.0, "ir1": -1000.0, "rad1": 300.0}
    sim = simulate(duration_s=60.0 if scenario == "drift" else DUR, seed=seed, **kw)
    rec = build_recording(sim)
    if scenario == "late_start":  # streams start 0-8 s late and the reference ends 0-4 s early (the case that gave 4/33 false oks)
        rng = np.random.default_rng(seed + 5)
        for sid, s in rec.streams.items():
            lo = s.t_ns[0] + int(rng.uniform(0, 8) * 1e9) if sid != rec.reference else s.t_ns[0]
            hi = s.t_ns[-1] - int(rng.uniform(0, 4) * 1e9) if sid == rec.reference else s.t_ns[-1]
            m = (s.t_ns >= lo) & (s.t_ns <= hi)
            s.t_ns = s.t_ns[m]
            s.data = {k: v[m] for k, v in s.data.items()}
    if scenario == "unknown_intrinsics":
        for s in rec.streams.values():
            if s.intrinsics is not None:
                w, h = s.intrinsics.width, s.intrinsics.height
                s.intrinsics = Intrinsics(fx=float(w), fy=float(w), cx=w / 2, cy=h / 2, width=w, height=h)
    return sim, rec


def run_one(args):
    scenario, seed = args
    import os

    from sensync import TimeAlignStage

    sim, rec = build_case(scenario, seed)
    t0 = rec.t0_ns
    try:
        TimeAlignStage(**json.loads(os.environ.get('STAGE_KW', '{}'))).run(rec)
        crashed = None
    except Exception as e:  # noqa: BLE001  - a crash is a result too
        crashed = f"{type(e).__name__}: {e}"
    rows = []
    for sid, s in rec.streams.items():
        if sid == rec.reference:
            continue
        est = s.meta.get("time_estimate") if hasattr(s, "meta") else None
        row = {"scenario": scenario, "seed": seed, "stream": sid, "crashed": crashed}
        if est is None:
            row.update(err_ms=None, status="no_result")
        else:
            truth = sim.true_delay_s(sid, t0 / 1e9 + est.t_ref_s)
            row.update(err_ms=float((est.offset_s - truth) * 1e3), status=est.status)
            if s.clock.applied:   # error of the whole applied clock model (offset + drift) at the ends of the recording
                A, B = sim.specs[rec.reference].time_model, sim.specs[sid].time_model
                e = (s.t_aligned_ns / 1e9 - A.to_sensor(B.to_true(s.t_ns / 1e9))) * 1e3
                k = max(1, len(e) // 10)
                row["edge_err_ms"] = float(max(abs(np.median(e[:k])), abs(np.median(e[-k:]))))
            row["ind"] = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v)
                          for k, v in asdict(est).items() if isinstance(v, (int, float))}
        rows.append(row)
    return rows


def summarize(rows):
    print(f"{'scenario':20s} {'sensor':7s} {'n':>3s} {'ok':>3s} {'false_ok':>8s} {'weak':>4s} {'none':>4s} "
          f"{'med edge|err| ok':>17s}   (wrong = |err|>{TOL_MS:.0f} ms)")
    for sc in SCENARIOS:
        for cls, members in (("camera", CAMERAS), ("radar", {"rad1"})):
            r = [x for x in rows if x["scenario"] == sc and x["stream"] in members]
            if not r:
                continue
            ok = [x for x in r if x["status"] == "ok"]
            false_ok = [x for x in ok if max(abs(x["err_ms"]), x.get("edge_err_ms", 0.0)) > TOL_MS]
            weak = [x for x in r if x["status"] == "weak"]
            none = [x for x in r if x["status"] == "no_result"]
            med = np.median([x.get("edge_err_ms", abs(x["err_ms"])) for x in ok]) if ok else float("nan")
            print(f"{sc:20s} {cls:7s} {len(r):3d} {len(ok):3d} {len(false_ok):8d} {len(weak):4d} {len(none):4d} "
                  f"{med:13.1f}ms")


if __name__ == "__main__":
    label = sys.argv[1]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    scen = sys.argv[3].split(",") if len(sys.argv) > 3 else SCENARIOS
    import os
    seed0 = int(os.environ.get('SEED0', '0'))
    jobs = [(sc, sd) for sc in scen for sd in range(seed0, seed0 + seeds)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        results = [r for rows in ex.map(run_one, jobs) for r in rows]
    Path(__file__).with_name(f"results_{label}.json").write_text(json.dumps(results, indent=1))
    summarize(results)
