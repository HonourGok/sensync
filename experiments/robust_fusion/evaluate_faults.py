"""Fault table on the official test recordings. The arbiter is fitted on the validation recordings only; for each fault in the
fitting list it is refitted WITHOUT that fault (leave-one-fault-out), the four 'unseen' faults are never fitted.
Usage: python evaluate_faults.py CACHE align_selfcal.json align_label.json OUT.json"""
import json
import pickle
import sys

import numpy as np

from arbiter import EXPERTS, Arbiter, HealthGate, Health, candidates, hit, located

FIT = ["clean", "ir_black", "ir_noise", "ir_blur", "ir_freeze", "rgb_black", "rgb_fog", "rgb_freeze", "rgb_shift"]
UNSEEN = ["ir_noise_mild", "ir_blur_mild", "ir_lowcontrast", "rgb_blur"]


def score(sel, frames):
    """sel: [(expert, confidence, emitted)] -> target located (share of target frames), wrong box emitted (share of all)."""
    ok = np.array([e != "none" and located(f, e) for (e, _, _), f in zip(sel, frames)])
    strict = np.array([e != "none" and hit(f["box"][e], f["gt"]) for (e, _, _), f in zip(sel, frames)])
    on = np.array([s[2] for s in sel])
    tgt = np.array([f["gt"] is not None for f in frames])
    return {"found": float((ok & on)[tgt].mean()), "wrong": float((~ok & on).mean()),
            "found_ir_frame": float((strict & on)[tgt].mean())}


def ece(p, y, n=10):
    p, y = np.asarray(p), np.asarray(y, float)
    b = np.minimum((p * n).astype(int), n - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(n) if (b == k).any()))


def main():
    cache, sc, lab, out = sys.argv[1:5]
    SPLIT = sys.argv[5] if len(sys.argv) > 5 else "test"
    sc, lab = json.load(open(sc))["maps"], json.load(open(lab))["maps"]

    def static(seq):                       # test: label-free self-calibration done before the fault; val: label-based map
        return np.array((sc[seq] if seq in sc else lab[seq[:15]])["matrix"], float)
    raw = {k: pickle.load(open(f"{cache}/{k}.pkl", "rb")) for k in FIT + UNSEEN}
    val = [r for r in raw["clean"] if r["row"]["split"] == "val"]
    hi, hr = Health().fit([r["s_ir"] for r in val]), Health().fit([r["s_rgb"] for r in val])
    # RGB and IR labels draw boxes differently: one size factor, from validation
    f0 = [f for f in candidates(val, static, hi, hr) if hit(f["box"]["rgb"], f["gt"])]
    ratio = float(np.median([np.sqrt(f["gt"][2] * f["gt"][3] / (f["box"]["rgb"][2] * f["box"]["rgb"][3])) for f in f0]))
    F = {k: candidates(v, static, hi, hr, ratio, fault=k) for k, v in raw.items()}
    Fn = {k: candidates(v, static, hi, hr, ratio, recalib=False, fault=k) for k, v in raw.items()}
    part = lambda D, k, s: [f for f in D[k] if f["split"] == s]  # noqa: E731
    res, conf = {}, {"gate": ([], []), "arb": ([], []), "mid": ([], [])}
    rng = np.random.default_rng(0)
    for k in FIT + UNSEEN:
        te = part(F, k, SPLIT)
        use = [x for x in FIT if x != k or k == "clean"]
        A = Arbiter().fit([f for x in use for f in part(F, x, "val")])
        V = Arbiter(veto=False).fit([f for x in use for f in part(F, x, "val")])
        N = Arbiter(use_health=False, veto=False).fit([f for x in use for f in part(F, x, "val")])
        S = {e: [(e, f["box"][e][4], f["box"][e][4] >= 0.3) for f in te] for e in EXPERTS}
        S["rgb_no_recalib"] = [("rgb", 0, f["box"]["rgb"][4] >= 0.3) for f in part(Fn, k, SPLIT)]
        S["max_score"] = [max(((e, f["box"][e][4], f["box"][e][4] >= 0.3) for e in EXPERTS), key=lambda t: t[1])
                          for f in te]
        G = HealthGate().fit([f for x in use for f in part(F, x, "val")])
        S["health_gate"] = [(e, p, e != "none" and f["box"][e][4] >= 0.3) for f in te for e, p in [G(f)]]
        for name, m in (("arbiter", A), ("arbiter_no_veto", V), ("arbiter_no_health", N)):
            S[name] = [(b, p, p >= 0.5) for b, p in map(m, te)]
        res[k] = {n: score(s, te) for n, s in S.items()}
        # paired sequence bootstrap of arbiter - mid_aux
        seqs = sorted({f["seq"] for f in te})
        d = []
        for s in seqs:
            i = [j for j, f in enumerate(te) if f["seq"] == s]
            a, b = (score([S[n][j] for j in i], [te[j] for j in i])["found"] for n in ("health_gate", "mid_aux"))
            d.append(a - b)
        bs = [np.mean(rng.choice(d, len(d))) for _ in range(2000)]
        res[k]["gain_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        res[k]["chosen"] = {e: float(np.mean([G(f)[0] == e for f in te])) for e in EXPERTS}
        res[k]["health_flag"] = {"ir": float(np.mean([f["health"][0] >= 0.5 or f["health"][1] > 0 for f in te])),
                                 "rgb": float(np.mean([f["health"][2] >= 0.5 or f["health"][3] > 0 for f in te]))}
        for n, s in (("gate", S["health_gate"]), ("arb", S["arbiter"]), ("mid", S["mid_aux"])):
            conf[n][0].extend(t[1] for t in s)
            conf[n][1].extend(t[0] != "none" and located(f, t[0]) for t, f in zip(s, te))
    res["ece"] = {n: ece(*v) for n, v in conf.items()}
    res["size_ratio"] = ratio
    q = [r for r in raw["clean"] if r["row"]["split"] == "test" and r["row"]["rgb_box"] is not None]
    res["rgb_native_found"] = float(np.mean([hit(r["rgb"][0], r["row"]["rgb_box"]) and r["rgb"][0][4] >= 0.3 for r in q]))
    print("RGB expert in its own image, own labels, clean:", res["rgb_native_found"])
    json.dump(res, open(out, "w"), indent=1)
    names = ["ir", "rgb", "mid_aux", "max_score", "arbiter_no_health", "arbiter", "health_gate"]
    print(f"{'found/wrong':15s}" + "".join(f"{n[:14]:>16s}" for n in names) + "   gain CI95      chosen ir/rgb/mid   flag ir/rgb")
    for k in FIT + UNSEEN:
        r = res[k]
        print(f"{k:15s}" + "".join(f"{r[n]['found']:9.3f}/{r[n]['wrong']:.3f}" for n in names),
              "  [%+.2f %+.2f]" % tuple(r["gain_ci95"]), " %.2f/%.2f/%.2f" % tuple(r["chosen"].values()),
              "  %.2f/%.2f" % tuple(r["health_flag"].values()))
    print("strict (IR frame only) found, mid_aux -> health_gate:", {k: (round(res[k]["mid_aux"]["found_ir_frame"], 3),
          round(res[k]["health_gate"]["found_ir_frame"], 3)) for k in FIT + UNSEEN})
    print("rgb_shift, rgb expert, no recalibration:", res["rgb_shift"]["rgb_no_recalib"], "| ECE", res["ece"], "| ratio", ratio)


if __name__ == "__main__":
    main()
