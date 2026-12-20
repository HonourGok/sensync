"""Is the reported sigma calibrated? z = (estimated - true offset) / sigma_s over runs where the gate said 'ok'.
std(z) ~ 1 is calibrated; > 1 over-confident, < 1 conservative. Usage: PYTHONPATH=. python bench/calib_z.py [n_seeds=14] [method=pearson|linear_map]
Scenarios: maneuver, big_offset, epoch_mismatch (30 s). The error is the offset error at the estimate's own reference time (t_ref)."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SC = ("maneuver", "big_offset", "epoch_mismatch")

def one(args):
    sc, seed, method = args
    from bench.stress import build_case
    from sensync import TimeAlignStage
    sim, rec = build_case(sc, seed); t0 = rec.t0_ns
    TimeAlignStage(method=method).run(rec)
    out = []
    for sid in ("rgb1", "ir1", "rad1"):
        e = rec.streams[sid].meta["time_estimate"]
        if e.status == "ok" and np.isfinite(e.sigma_s) and e.sigma_s > 0:
            out.append((sid, (e.offset_s - sim.true_delay_s(sid, t0 / 1e9 + e.t_ref_s)) / e.sigma_s))
    return out

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    method = sys.argv[2] if len(sys.argv) > 2 else "pearson"
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = [r for rows in ex.map(one, [(sc, s, method) for sc in SC for s in range(100, 100 + n)]) for r in rows]
    for sid in ("rgb1", "ir1", "rad1"):
        v = np.array([z for s, z in res if s == sid])
        if len(v): print(f"{method:10s} {sid}: n={len(v):3d} std(z)={v.std():.2f} median|z|={np.median(np.abs(v)):.2f} frac|z|<2={np.mean(np.abs(v) < 2):.2f}")
