"""Which uncertainty indicator separates wrong offsets from right ones? Usage: python bench/analyze_gate.py results_X.json [validation.json]"""
import json
import sys
from pathlib import Path

import numpy as np

TOL_MS = 33.0
INF = 1e9


def load(p):
    rows = [r for r in json.loads(Path(p).read_text()) if r.get("ind")]
    for r in rows:
        r["wrong"] = abs(r["err_ms"]) > TOL_MS
        for k in ("block_std_s", "sigma_s"):
            r["ind"][k] = INF if r["ind"].get(k) is None else r["ind"][k]
    return rows


def stats(rows, key):
    right = [r["ind"][key] for r in rows if not r["wrong"]]
    wrong = [r["ind"][key] for r in rows if r["wrong"]]
    f = lambda a: ("min %.3g med %.3g max %.3g" % (min(a), np.median(a), max(a))) if a else "-"  # noqa: E731
    print(f"  {key:12s} right[{len(right):3d}]: {f(right)}\n  {'':12s} wrong[{len(wrong):3d}]: {f(wrong)}")


def rule_eval(rows, name, fn):
    acc = [r for r in rows if fn(r["ind"])]
    false_ok = [r for r in acc if r["wrong"]]
    right = [r for r in rows if not r["wrong"]]
    kept_right = [r for r in acc if not r["wrong"]]
    print(f"  {name:48s} accepted {len(acc):3d}/{len(rows)}  false_ok {len(false_ok):2d}  "
          f"right kept {len(kept_right)}/{len(right)}")
    return len(false_ok), len(kept_right)


if __name__ == "__main__":
    train = load(sys.argv[1])
    print(f"{len(train)} runs, {sum(r['wrong'] for r in train)} wrong (|err|>{TOL_MS} ms)")
    for k in ("peak_r", "ambiguity_r", "block_std_s", "sigma_s", "overlap_s"):
        stats(train, k)
    print("\nthreshold sweeps (training):")
    for kind in ("block_std_s", "sigma_s"):
        for th in (0.01, 0.02, 0.03, 0.05, 0.08, 0.1):
            rule_eval(train, f"{kind} <= {th * 1e3:.0f} ms", lambda i, kind=kind, th=th: i[kind] <= th and i["peak_r"] > 0.5 and not i["at_boundary"])
    for bt, st in ((0.05, 0.03), (0.05, 0.05), (0.03, 0.03), (0.08, 0.05)):
        rule_eval(train, f"block<={bt * 1e3:.0f} & sigma<={st * 1e3:.0f} ms",
                  lambda i, bt=bt, st=st: i["block_std_s"] <= bt and i["sigma_s"] <= st and i["peak_r"] > 0.5 and not i["at_boundary"])
    if len(sys.argv) > 2:
        val = load(sys.argv[2])
        print(f"\nVALIDATION on fresh seeds: {len(val)} runs, {sum(r['wrong'] for r in val)} wrong")
        for bt, st in ((0.05, 0.03), (0.05, 0.05), (0.03, 0.03), (0.08, 0.05)):
            rule_eval(val, f"block<={bt * 1e3:.0f} & sigma<={st * 1e3:.0f} ms",
                      lambda i, bt=bt, st=st: i["block_std_s"] <= bt and i["sigma_s"] <= st and i["peak_r"] > 0.5 and not i["at_boundary"])
