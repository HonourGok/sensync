"""python switch.py RUNS OUT : hand over to the model of the healthy sensor, then evaluate with `python evaluate.py OUT`.

The health head of `any` says which cameras work. Both work -> a fusion model decides. Only one works -> the model trained on that camera
alone decides, because it never learned to lean on the other one. Nothing is trained here; no label is used.
  sw_any / sw_concat : the fusion model for "both work" is any / concat
  sw_top             : for "both work", whichever of any and concat has the higher score
Idea found after seeing the first (GPU) run, so that run is exploratory for it; the CPU run is the test (PLAN.md).
"""
import glob
import os
import sys

import numpy as np

import evaluate as E
from data import SEEN, UNSEEN

load = lambda p: np.load(p, allow_pickle=True)[0]


def combine(R, both):
    out = {}
    for c, rows in R["any"].items():
        one = {s: R[s][c if c in R[s] else "clean"] for s in ("rgb", "ir")}      # the other camera's fault does not reach a single-camera model
        q = []
        for i, r in enumerate(rows):
            ok = [h > 0.5 and c != f"{s}_missing" for h, s in zip(r["health"], ("rgb", "ir"))]
            pick = one["rgb"][i] if ok == [True, False] else one["ir"][i] if ok == [False, True] else \
                max((R[k][c][i] for k in both), key=lambda t: t["det"][0][0])
            assert (pick["video"], pick["frame"]) == (r["video"], r["frame"])
            q.append({**r, "det": pick["det"]})
        out[c] = q
    return out


def summary(dst):
    """Mean over groups of faults, per model, and paired differences with intervals over filming places."""
    J = {}
    for p in sorted(glob.glob(f"{dst}/*_f?_s?.npy")):
        k = os.path.basename(p)[:-4].rsplit("_", 2)[0]
        for c, rr in load(p).items():
            J.setdefault(k, {}).setdefault(c, []).extend(q for q in (E.judge(r, c) for r in rr) if q)
    G = {"clean": ["clean"]}
    for s in ("rgb", "ir"):
        G[f"{s} broken, seen"] = [f"{s}_{k}" for k in ("missing",) + SEEN]
        G[f"{s} broken, unseen"] = [f"{s}_{k}" for k in UNSEEN]
    G["all 18 faults"] = [c for g, q in G.items() if g != "clean" for c in q]
    V = {}
    for k in J:
        pv = {c: E.per_video(q, lambda r: r[2]) for c, q in J[k].items()}
        V[k] = {g: {v: np.mean([pv.get(c, pv["clean"])[v] for c in q]) for v in pv["clean"]} for g, q in G.items()}
    print("## joint, by group of faults\n\n| condition | " + " | ".join(V) + " |\n" + "|---" * (len(V) + 1) + "|")
    for g in G:
        print(f"| {g} | " + " | ".join(f"{E.macro(V[k][g]):.3f}" for k in V) + " |")
    print()
    for k in V:
        for o in ("any", "concat", "rgb", "ir"):
            if k.startswith("sw_"):
                print(f"{k} - {o}: " + "; ".join("%s %+.3f [%+.3f, %+.3f]" % (g, *E.boot(V[k][g], V[o][g])) for g in G))


def main(runs, dst):
    os.makedirs(dst, exist_ok=True)
    for p in sorted(glob.glob(f"{runs}/any_f?_s?.npy")):
        tail = os.path.basename(p)[3:]
        R = {k: load(f"{runs}/{k}{tail}") for k in ("any", "concat", "rgb", "ir")}
        for name, both in (("any", ["any"]), ("concat", ["concat"]), ("top", ["any", "concat"])):
            np.save(f"{dst}/sw_{name}{tail}", np.array([combine(R, both)], dtype=object), allow_pickle=True)
        for k, v in R.items():
            np.save(f"{dst}/{k}{tail}", np.array([v], dtype=object), allow_pickle=True)
        H = {c: np.mean([[h > 0.5 for h in r["health"]] for r in q], 0).round(3).tolist() for c, q in R["any"].items()}
        print("called healthy (rgb, ir)", tail, H)
    summary(dst)


if __name__ == "__main__":
    main(*sys.argv[1:])
