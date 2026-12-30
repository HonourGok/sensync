"""python evaluate.py RUNS -> tables (PLAN.md). Unit = video; classes weighted equally; intervals = bootstrap over filming places.

joint  : the top box is on a target (centre within max(6 px, half its size)) AND has the right class
decided/error: three-way output "bird / drone / not sure". The confidence threshold comes from conformal risk control on the OTHER folds'
         out-of-fold videos (clean + seen faults), separately for each sensor state the model itself reports, for error <= ALPHA.
"""
import collections
import glob
import json
import os
import sys

import numpy as np

from data import SEEN, UNSEEN

ALPHA = 0.10
FOLDS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "folds.json")))


def judge(r, cond):
    d = r["det"][0]
    g = r["gt"][r["gt"][:, 0] >= 0]
    if not len(g):
        return None
    e = np.hypot(g[:, 1] - d[3], g[:, 2] - d[4]) - np.maximum(6, np.maximum(g[:, 3], g[:, 4]) / 2)
    j = int(e.argmin())
    loc = e[j] <= 0
    ok = loc and int(d[2] > d[1]) == int(g[j, 0])
    state = [1, 1] if r["health"] is None else [int(h > 0.5) for h in r["health"]]
    if cond.endswith("_missing"):                       # the system knows when a sensor delivers nothing at all
        state["ir" in cond] = 0
    return float(d[0]), bool(loc), bool(ok), tuple(state), r["video"]


def crc_threshold(rows, n_min=10):
    """Smallest threshold whose corrected per-video risk P(decided and wrong) is <= ALPHA; inf = never decide."""
    v = collections.defaultdict(list)
    for s, _, ok, _, vid in rows:
        v[vid].append((s, ok))
    n = len(v)
    if n < n_min:
        return np.inf
    best = np.inf
    for t in np.unique(np.quantile([r[0] for r in rows], np.linspace(0, 1, 101)))[::-1]:
        risk = np.mean([np.mean([s >= t and not ok for s, ok in q]) for q in v.values()])
        if (n * risk + 1) / (n + 1) > ALPHA:
            break
        best = t
    return best


def per_video(rows, f):
    v = collections.defaultdict(list)
    for r in rows:
        v[r[4]].append(f(r))
    return {k: float(np.mean(q)) for k, q in v.items()}


def macro(pv, videos=None):
    c = [[pv[v] for v in (videos or pv) if ("DRONE" in v) == k] for k in (False, True)]
    return float(np.mean([np.mean(x) for x in c if x]))


def boot(a, b, n=2000, seed=0):
    rng, scenes = np.random.default_rng(seed), collections.defaultdict(list)
    for v in a:
        scenes[FOLDS[v]["scene"]].append(v)
    k, d = list(scenes), []
    while len(d) < n:
        vs = [v for i in rng.integers(len(k), size=len(k)) for v in scenes[k[i]]]
        if len({("DRONE" in v) for v in vs}) == 2:
            d.append(macro(a, vs) - macro(b, vs))
    return macro(a) - macro(b), *np.percentile(d, [2.5, 97.5])


def main(runs):
    J = collections.defaultdict(lambda: collections.defaultdict(dict))        # kind -> condition -> fold -> rows
    for p in sorted(glob.glob(f"{runs}/*_f?_s?.npy")):
        kind, f, _ = os.path.basename(p)[:-4].rsplit("_", 2)
        for c, rr in np.load(p, allow_pickle=True)[0].items():
            J[kind][c][int(f[1])] = [q for q in (judge(r, c) for r in rr) if q]
    conds = ["clean"] + [f"{s}_{k}" for s in ("rgb", "ir") for k in ("missing",) + SEEN + UNSEEN]
    joint, L = collections.defaultdict(dict), ["| condition | " + " | ".join(J) + " |", "|---" * (len(J) + 1) + "|"]
    for c in conds:
        row = []
        for k in J:
            cc = c if c in J[k] else "clean"          # a fault of the other camera does not touch a single-camera model
            joint[k][c] = per_video([r for f in J[k][cc].values() for r in f], lambda r: r[2])
            row.append(f"{macro(joint[k][c]):.3f}" if joint[k][c] else "-")
        L.append(f"| {c} | " + " | ".join(row) + " |")
    print("## joint: found and right class\n\n" + "\n".join(L) + "\n")
    if "any" in J:
        for o in J:
            if o != "any":
                for c in ("clean", "ir_missing", "rgb_missing"):
                    if joint[o][c] and set(joint[o][c]) == set(joint["any"][c]):
                        print("any - %s, %s: %+.3f [%+.3f, %+.3f]" % (o, c, *boot(joint["any"][c], joint[o][c])))
    print(f"\n## three-way decision, promised error <= {ALPHA}\n\n| condition | " + " | ".join(f"{k}: decided / error" for k in J) + " |\n" + "|---" * (len(J) + 1) + "|")
    for c in conds:
        row = []
        for k in J:
            if c not in J[k]:
                row.append("-")
                continue
            dec, err = [], []
            for f, rows in J[k][c].items():
                cal = [r for cc in J[k] if cc == "clean" or cc.split("_")[1] in ("missing",) + SEEN for g, q in J[k][cc].items() if g != f for r in q]
                T = {s: crc_threshold([r for r in cal if r[3] == s]) for s in {r[3] for r in rows}}
                dec += [(0, 0, r[0] >= T[r[3]], 0, r[4]) for r in rows]
                err += [(0, 0, r[0] >= T[r[3]] and not r[2], 0, r[4]) for r in rows]
            g = lambda x: np.mean(list(per_video(x, lambda r: r[2]).values()))
            row.append(f"{g(dec):.2f} / {g(err):.3f}")
        print(f"| {c} | " + " | ".join(row) + " |")


if __name__ == "__main__":
    main(sys.argv[1])
