"""Pre-registered analysis (PROTOCOL.md). python report.py DETS OUT_DIR"""
import json
import os
import pickle
import sys

import numpy as np

from faults import TEST_SEEN, TEST_UNSEEN
from evaluate import average_precision

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = {"20190925_111757_1_5", "20190925_124000_1_5", "20190925_124612_1_5", "20190925_134301_1_2", "20190925_193610_1_5",
       "20190925_200805_1_5", "20190926_095902_1_4", "20190926_102042_1_4", "20190926_111509_1_5", "20190926_134054_1_4"}
GATE = json.load(open(f"{HERE}/../gate.json"))["health"]
FAULTS = TEST_SEEN + TEST_UNSEEN
PX = 10.0


def c(b):
    return np.asarray(b[:2]) + np.asarray(b[2:4]) / 2


def dead(x):
    return x[4] < 0.05 or (x[0] < 10 and x[1] < 5)


def claims(f):
    """method -> (score, point on the IR image, point on the RGB image (static-map IR grid))"""
    d, out = f["det"], {}
    p = c(d["ir"][0])
    out["ir"] = (d["ir"][0][4], p, p)
    q = f["M"] @ np.array([*c(d["rgb"][0]), 1.0])
    q = q[:2] / q[2]
    out["rgb"] = (d["rgb"][0][4], q, q)
    p = c(d["mid_aux"][0])
    out["mid_aux"] = (d["mid_aux"][0][4], p, p - f["off"])
    out["max_score"] = max((out[k] for k in ("ir", "rgb", "mid_aux")), key=lambda t: t[0])
    di, dr = dead(f["raw"][0]), dead(f["raw"][1])
    ok = ("ir", "rgb", "mid_aux") if not (di or dr) else (() if di and dr else (("rgb",) if di else ("ir",)))
    out["health_gate"] = max((out[k] for k in ok), key=lambda t: t[0]) if ok else (0.0, np.full(2, -1e6), np.full(2, -1e6))
    for n, v in d.items():
        if isinstance(v, tuple):
            a, b = v[0][0], v[1][0]
            best = c(a) if a[4] >= b[4] else c(b)                  # one claim for `located`, like every other method
            out[n] = (max(a[4], b[4]), c(a), best, best)
    return out


def judge(f):
    gi = None if np.isnan(f["ir_box"]).any() else c(f["ir_box"])
    gr = None if np.isnan(f["rgb_box"]).any() else c(f["rgb_box"])
    near = lambda p, g: g is not None and np.linalg.norm(p - g) <= PX  # noqa: E731
    r = {}
    for n, t in claims(f).items():
        li = t[3] if len(t) == 4 else t[1]
        r[n] = (float(t[0]), near(t[1], gi), near(li, gi) or near(t[2], gr))
    return r, gi is not None or gr is not None, gi is not None


def main():
    dets, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    J = {}
    for sp in ("val", "test"):
        for k in ["clean"] + FAULTS:
            p = f"{dets}/{sp}_{k}.pkl"
            if os.path.exists(p):
                J[sp, k] = [(f["seq"], *judge(f), f) for f in pickle.load(open(p, "rb"))]
    names = list(J["test", "clean"][0][1])
    # threshold per method: maximises (target located) - (wrong box) on validation, clean + seen families
    thr = {}
    for n in names:
        x = [(r[1][n][0], r[1][n][2], r[2]) for k in ["clean"] + TEST_SEEN for r in J.get(("val", k), [])]
        s, ok = np.array([v[0] for v in x]), np.array([v[1] for v in x])
        o = np.argsort(-s)
        thr[n] = float(s[o][np.argmax(np.cumsum(np.where(ok[o], 1, -1)))])
    kinds = {}
    for n in names:
        kinds.setdefault(n.rsplit("_s", 1)[0] if n.rsplit("_s", 1)[-1].isdigit() else n, []).append(n)

    def table(sel):
        """rate[kind][metric][fault] -> per-recording values (seeds averaged)"""
        T = {}
        for kd, ns in kinds.items():
            T[kd] = {m: {} for m in ("ir_frame", "located", "wrong")}
            for k in ["clean"] + FAULTS:
                R = [r for r in J["test", k] if sel(r[0])]
                recs = sorted({r[0][:15] for r in R})
                for m in T[kd]:
                    v = []
                    for rec in recs:
                        q = [r for r in R if r[0][:15] == rec]
                        w = []
                        for n in ns:
                            if m == "wrong":
                                w.append(np.mean([r[1][n][0] >= thr[n] and not r[1][n][2] for r in q]))
                            else:
                                has = 3 if m == "ir_frame" else 2
                                z = [r[1][n][0] >= thr[n] and r[1][n][1 if m == "ir_frame" else 2] for r in q if r[has]]
                                w.append(np.mean(z) if z else np.nan)
                        v.append(float(np.mean(w)))
                    T[kd][m][k] = v
        return T
    rng = np.random.default_rng(0)

    def diff(T, a, b, m, fs):
        d = np.mean([np.array(T[a][m][k]) - np.array(T[b][m][k]) for k in fs], 0)
        d = d[np.isfinite(d)]
        bs = [np.mean(rng.choice(d, len(d))) for _ in range(5000)]
        return {"diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    res = {"threshold": thr, "kinds": kinds}
    md = ["# Sonuçlar (PROTOCOL.md planına göre)\n"]
    for tag, sel in (("ana: önceden bakılmamış diziler", lambda s: s not in DEV), ("önceden bakılan 10 dizi", lambda s: s in DEV)):
        if not any(sel(r[0]) for r in J["test", "clean"]):
            continue
        T = table(sel)
        r = {"mean": {kd: {m: {k: float(np.nanmean(v)) for k, v in x.items()} for m, x in t.items()} for kd, t in T.items()}}
        r["faults_mean"] = {kd: {m: float(np.mean([r["mean"][kd][m][k] for k in FAULTS])) for m in T[kd]} for kd in T}
        r["unseen_mean"] = {kd: {m: float(np.mean([r["mean"][kd][m][k] for k in TEST_UNSEEN])) for m in T[kd]} for kd in T}
        if "full" in T:
            h = {"H1 clean ir_frame full - mid_aux": diff(T, "full", "mid_aux", "ir_frame", ["clean"]),
                 "H2 located full - max_score": diff(T, "full", "max_score", "located", FAULTS),
                 "H3 ir_frame full - max_score": diff(T, "full", "max_score", "ir_frame", FAULTS)}
            h["H2b wrong max_score - full"] = diff(T, "max_score", "full", "wrong", FAULTS)
            if "augment" in T:
                h["H4 ir_frame full - augment"] = diff(T, "full", "augment", "ir_frame", FAULTS)
            for k, v in h.items():
                v["pass"] = v["diff"] >= -0.01 if k.startswith("H1") else (v["diff"] >= 0 if k.startswith("H2b") else v["ci95"][0] > 0)
            r["hypotheses"] = h
        r["n_frames"] = sum(sel(x[0]) for x in J["test", "clean"])
        res[tag] = r
        md.append(f"## {tag} ({r['n_frames']} kare)\n")
        for m in ("ir_frame", "located", "wrong"):
            md.append(f"**{m}**\n\n| durum | " + " | ".join(T) + " |\n|" + "---|" * (len(T) + 1))
            for k in ["clean"] + FAULTS:
                md.append(f"| {k}{' *' if k in TEST_UNSEEN else ''} | " + " | ".join(f"{r['mean'][kd][m][k]:.3f}" for kd in T) + " |")
            md.append("| **bozulma ort.** | " + " | ".join(f"**{r['faults_mean'][kd][m]:.3f}**" for kd in T) + " |")
            md.append("| görülmemiş ort. * | " + " | ".join(f"{r['unseen_mean'][kd][m]:.3f}" for kd in T) + " |\n")
        for k, v in r.get("hypotheses", {}).items():
            md.append(f"- {k}: {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] -> {'TUTTU' if v['pass'] else 'TUTMADI'}")
        md.append("")
    ap = {}
    for n in ["ir", "mid_aux"] + [x for x in names if x not in ("ir", "rgb", "mid_aux", "max_score", "health_gate")]:
        for k in ["clean"] + FAULTS:
            F = [x[4] for x in J["test", k]]
            D = [f["det"][n][0] if isinstance(f["det"][n], tuple) else f["det"][n] for f in F]
            ap.setdefault(n, {})[k] = average_precision(D, [None if np.isnan(f["ir_box"]).any() else f["ir_box"] for f in F], 0.5)
    res["AP50_ir_labels_all_test"] = ap
    md.append("## AP50 (IR etiketleri, bütün test dizileri)\n\n| durum | " + " | ".join(ap) + " |\n|" + "---|" * (len(ap) + 1))
    md += [f"| {k} | " + " | ".join(f"{ap[n][k]:.3f}" for n in ap) + " |" for k in ["clean"] + FAULTS]
    json.dump(res, open(f"{out}/results.json", "w"), indent=1)
    open(f"{out}/results.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
