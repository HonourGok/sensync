"""python run.py DATA CANDIDATES GIT OUT [FLIGHT ...] [--healthy] : every method, sensor subset and fault; one pickle per flight."""
import argparse
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

import calib  # noqa: E402
from data import FAULTS, FLIGHTS, S3D, SENSORS, Cam, Teacher, break_sensor, flight  # noqa: E402
from tracker import run  # noqa: E402

START = 0.3


def prepare(m, te):
    o = {k: te.apply(k, m[k]) for k in S3D}
    o["cam"] = {"t": m["cam"]["t"], "z": m["cam"]["uv"]}
    return o


def jobs(healthy):
    j = [("plain", c, None, None) for c in [(k,) for k in S3D] + [tuple(SENSORS)]]
    j += [("learned", c, None, None) for n in range(1, 5) for c in itertools.combinations(SENSORS, n) if c != ("cam",)]
    j += [("checked", tuple(SENSORS), None, None)]
    if not healthy:
        j += [(m, tuple(SENSORS), k, f) for m in ("plain", "learned", "checked") for k in SENSORS for f in FAULTS]
    return j


def one(a):
    s, d, w, git, js = a
    te, cam = Teacher(w, d, s), Cam(git, s)
    m, (T, G) = flight(w, d, s, te)
    grid = np.arange(T[0], T[-1], 0.1)
    g, ok = calib.gt_at(T, G, grid)
    grid, g = grid[ok], g[ok]
    t0, R = T[0] + START * (T[-1] - T[0]), {}
    for me, c, k, f in js:
        q, log, b = prepare(break_sensor(m, k, f, t0) if f else m, te), [], time.time()
        o = run(q, cam, grid, c, me != "plain", me == "checked", log)
        err, sg = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
        use, dis = [None] * len(grid), np.zeros(len(grid), bool)
        for i, t in enumerate(grid):
            if t in o:
                err[i], sg[i], use[i], dis[i] = np.linalg.norm(o[t][0] - g[i]), *o[t][1:]
        R[me, c, k, f] = {"t": grid - T[0], "err": err, "sigma": sg, "use": use, "disputed": dis, "log": [(round(float(a - T[0]), 1), *r) for a, *r in log],
                          "after": grid >= t0, "sec": time.time() - b}
    return s, {"runs": R, "start": float(T[0]), "cal": te.cal, "base": te.base}


def main():
    ap = argparse.ArgumentParser()
    for x in ("data", "cand", "git", "out"):
        ap.add_argument(x)
    ap.add_argument("flights", nargs="*", default=FLIGHTS), ap.add_argument("--healthy", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    J = jobs(a.healthy)
    parts = [(s, a.data, a.cand, a.git, J[i::4]) for s in a.flights for i in range(4)]
    R = {}
    with ProcessPoolExecutor(4) as ex:
        for s, r in ex.map(one, parts):
            R.setdefault(s, {"runs": {}})
            R[s]["runs"].update(r.pop("runs"))
            R[s].update(r)
    for s, r in R.items():
        pickle.dump(r, open(f"{a.out}/{s}.pkl", "wb"))
        for (me, c, k, f), v in r["runs"].items():
            if f is None:
                e = v["err"]
                print(f"{s:7}{me:8}{'+'.join(c):20} found@1m {np.nanmean(np.where(np.isnan(e), 0, e < 1)):.3f} covered {np.mean(~np.isnan(e)):.3f} "
                      f"median {np.nanmedian(e) if (~np.isnan(e)).any() else np.nan:.2f} m, >3 m {np.nanmean(e > 3):.3f}, {v['sec']:.1f} s", v["log"][:4])


if __name__ == "__main__":
    main()
