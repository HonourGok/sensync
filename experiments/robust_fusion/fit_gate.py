"""Fit the deployable health gate on validation frames -> gate.json (no sklearn needed at run time).
Usage: python fit_gate.py CACHE align_selfcal.json align_label.json gate.json"""
import glob
import json
import os
import pickle
import sys

import numpy as np

from arbiter import Health, HealthGate, candidates
from evaluate_faults import FIT

cache, sc, lab, out = sys.argv[1:5]
sc, lab = json.load(open(sc))["maps"], json.load(open(lab))["maps"]
static = lambda s: np.array((sc[s] if s in sc else lab[s[:15]])["matrix"], float)  # noqa: E731
raw = {k: [r for r in pickle.load(open(f"{cache}/{k}.pkl", "rb")) if r["row"]["split"] == "val"] for k in FIT}
hi, hr = (Health().fit([r[s] for r in raw["clean"]]) for s in ("s_ir", "s_rgb"))
G = HealthGate().fit([f for k, v in raw.items() for f in candidates(v, static, hi, hr, fault=k)])
json.dump({"health": {n: {"lo": h.lo.tolist(), "hi": h.hi.tolist(), "w": h.w.tolist()} for n, h in (("ir", hi), ("rgb", hr))},
           "coef": G.m.coef_[0].tolist(), "intercept": float(G.m.intercept_[0])}, open(out, "w"), indent=1)
print(open(out).read())
