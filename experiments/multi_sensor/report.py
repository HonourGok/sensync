"""python report.py RUNS CANDIDATES : tables for results.md (stdout)."""
import json
import os
import pickle
import sys

import numpy as np

from data import FAULTS, FLIGHTS, S3D, SENSORS

P = {s: pickle.load(open(f"{sys.argv[1]}/{s}.pkl", "rb")) for s in FLIGHTS if os.path.exists(f"{sys.argv[1]}/{s}.pkl")}
R, START = {s: p["runs"] for s, p in P.items()}, {s: p["start"] for s, p in P.items()}
ALL, HELD = tuple(SENSORS), [s for s in R if s not in ("Avata", "Mavic2")]
NAME = {"avia": "Livox Avia", "mid": "Mid-360", "radar": "radar", "cam": "camera"}


def found(v, after=False):
    e = v["err"][v["after"]] if after else v["err"]
    return float(np.mean(e < 1))


def wrong(v, after=False):
    e = v["err"][v["after"]] if after else v["err"]
    return float(np.mean(e > 1))


def row(name, f):
    v = [f(s) for s in R]
    print(f"| {name} | " + " | ".join(f"{x:.3f}" for x in v) + f" | **{np.mean(v):.3f}** | {np.mean([x for x, s in zip(v, R) if s in HELD]):.3f} |")


HEAD = "| | " + " | ".join(R) + " | mean | mean of the 3 untouched flights |\n|" + "---|" * (len(R) + 3)
print("## Time the drone is located within 1 m (share of ALL time with ground truth, healthy sensors)\n\n" + HEAD)
for k in S3D:
    row(f"{NAME[k]} alone, plain", lambda s: found(R[s]["plain", (k,), None, None]))
    row(f"{NAME[k]} alone, learned", lambda s: found(R[s]["learned", (k,), None, None]))
row("two LiDARs, learned", lambda s: found(R[s]["learned", ("avia", "mid"), None, None]))
row("radar + camera, learned", lambda s: found(R[s]["learned", ("radar", "cam"), None, None]))
row("no Livox Avia, learned", lambda s: found(R[s]["learned", ("mid", "radar", "cam"), None, None]))
row("no Mid-360, learned", lambda s: found(R[s]["learned", ("avia", "radar", "cam"), None, None]))
for m in ("plain", "learned", "checked"):
    row(f"four sensors, {m}", lambda s: found(R[s][m, ALL, None, None]))
print("\n## Tracked but more than 1 m off (healthy sensors, four sensors)\n\n" + HEAD)
for m in ("plain", "learned", "checked"):
    row(m, lambda s: wrong(R[s][m, ALL, None, None]))
print("\n## Median error, m (four sensors)\n\n" + HEAD)
for m in ("plain", "learned", "checked"):
    row(m, lambda s: float(np.nanmedian(R[s][m, ALL, None, None]["err"])))

if ("checked", ALL, "avia", "shift") in next(iter(R.values())):
    print("\n## One sensor breaks at 30 % of the flight: located within 1 m / tracked but wrong, after the fault, mean over flights\n")
    print("| fault | sensor | plain | learned | learned + self check |\n|---|---|---|---|---|")
    G = {m: [] for m in ("plain", "learned", "checked")}
    for f in FAULTS:
        for k in SENSORS:
            c = []
            for m in G:
                a, b = (np.mean([g(R[s][m, ALL, k, f], True) for s in R]) for g in (found, wrong))
                G[m].append([[g(R[s][m, ALL, k, f], True) for s in R] for g in (found, wrong)])
                c.append(f"{a:.3f} / {b:.3f}")
            print(f"| {f} | {NAME[k]} | " + " | ".join(c) + " |")
    G = {m: np.array(v) for m, v in G.items()}           # fault-sensor, metric, flight
    print("| **mean** | | " + " | ".join(f"**{v[:, 0].mean():.3f} / {v[:, 1].mean():.3f}**" for v in G.values()) + " |")
    h = [i for i, s in enumerate(R) if s in HELD]
    print("| mean of the 3 untouched flights | | " + " | ".join(f"{v[:, 0][:, h].mean():.3f} / {v[:, 1][:, h].mean():.3f}" for v in G.values()) + " |")


def group(v):
    """0: a LiDAR reported within the last second, 1: only radar, 2: camera alone or nothing."""
    return np.array([-1 if u is None else 0 if u & {"avia", "mid"} else 1 if "radar" in u else 2 for u in v["use"]])


def side(s, v):
    """Largest side of the target as the LiDARs have seen it so far (running median over dense, near clusters), at every readout time."""
    T0, out = START[s], []
    for k in ("livox_avia", "lidar_360"):
        z = np.load(f"{sys.argv[2]}/{k}_{s}.npz")
        m = (z["n"] >= 10) & (np.linalg.norm(z["xyz"], axis=1) < 12)
        out += list(zip(z["t"][m] - T0, z["size"][m].max(1)))
    t, x = np.array(sorted(out)).T
    n = np.searchsorted(t, v["t"])
    med = np.array([np.median(x[:i]) if i >= 5 else 0.5 for i in range(len(x) + 1)])
    return med[n]


def radius_table(title, sized):
    print(f"\n## {title}\n")
    print("| flight | condition | kept | median radius, m | LiDAR in the last second: kept, radius, share | radar only | camera or none |\n|---|---|---|---|---|---|---|")
    kept = {}
    half = {(s, i): side(s, v) / 2 if sized else 0.0 for s in R for i, v in R[s].items() if i[0] != "plain"}
    for s in R:
        q = []
        for g in range(3):
            a = [np.concatenate([(np.maximum(v["err"] - half[o, i], 0) / v["sigma"])[group(v) == g] for i, v in R[o].items() if i[0] == "learned" and i[3] is None])
                 for o in R if o != s]                                            # every sensor subset, so that each kind of evidence occurs
            w = np.concatenate([np.full(len(x), 1 / len(x)) for x in a if len(x)])     # every flight counts the same
            a = np.concatenate(a)
            o = np.argsort(a)
            q.append(a[o][min(np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.9), len(a) - 1)])
        for name, keys in (("healthy", [(None, None)]), ("one sensor broken", [(k, f) for k in SENSORS for f in FAULTS])):
            E, D, U = [], [], []
            for k, f in keys:
                i = ("checked", ALL, k, f)
                if i in R[s]:
                    v = R[s][i]
                    m = (group(v) >= 0) & (v["after"] if f else True)
                    E.append(v["err"][m]), D.append((half[s, i] + v["sigma"] * np.array(q)[group(v)])[m]), U.append(group(v)[m])
            if E:
                E, D, U = map(np.concatenate, (E, D, U))
                kept.setdefault(name, {})[s] = float(np.mean(E <= D))
                print(f"| {s} | {name} | {np.mean(E <= D):.3f} | {np.median(D):.2f} | " + " | ".join(
                    f"{np.mean((E <= D)[U == g]):.2f}, {np.median(D[U == g]):.2f}, {np.mean(U == g):.2f}" if (U == g).any() else "none" for g in range(3)) + " |")
    return kept["healthy"]


K4 = radius_table("Radius promised to contain the drone in 90 % of the cases (limit learned on the other four flights)", False)
radius_table("EXPLORATORY, added after seeing the table above: the same with half the LiDAR-measured size of the target added to the radius", True)

print("\n## Expectations written before the run\n")
best = {s: max(found(R[s][m, (k,), None, None]) for k in S3D for m in ("plain", "learned")) for s in R}
f = {m: {s: found(R[s][m, ALL, None, None]) for s in R} for m in ("plain", "learned", "checked")}
print("- K1 (learned fusion beats the best single sensor on every flight):", all(f["learned"][s] > best[s] for s in R), json.dumps({s: [round(best[s], 3), round(f["learned"][s], 3)] for s in R}))
print("- K2 (learned beats plain fusion on average):", round(np.mean(list(f["plain"].values())), 3), "->", round(np.mean(list(f["learned"].values())), 3))
if ("checked", ALL, "avia", "shift") in next(iter(R.values())):
    print(f"- K3 (self check at least +0.05 located under faults, at most -0.01 healthy): {G['checked'][:, 0].mean() - G['learned'][:, 0].mean():+.3f} faults, "
          f"{np.mean([f['checked'][s] - f['learned'][s] for s in R]):+.3f} healthy; wrong position {G['learned'][:, 1].mean():.3f} -> {G['checked'][:, 1].mean():.3f}")
print("- K4 (90 % radius keeps at least 85 % on every flight):", all(v >= 0.85 for v in K4.values()), {s: round(v, 3) for s, v in K4.items()})
