"""Threshold and confidence of the demo (one seed of `full` behind the health check). Validation recordings only.
python fit_demo_gate.py DETS NAME -> demo_gate.json. A frozen or dark camera is replaced by the other camera's own detector."""
import json
import os
import pickle
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

import report as R


def pick(f, r, n):
    di, dr = R.dead(f["raw"][0]), R.dead(f["raw"][1])
    return (0.0, False, False) if di and dr else (r["rgb"] if di else (r["ir"] if dr else r[n]))


if __name__ == "__main__":
    s, y, sm, ym = [], [], [], []
    for k in ["clean"] + R.TEST_SEEN:
        for f in pickle.load(open(f"{sys.argv[1]}/val_{k}.pkl", "rb")):
            r = R.judge(f)[0]
            t = pick(f, r, sys.argv[2])
            s.append(t[0]), y.append(t[2]), sm.append(r["mid_aux"][0]), ym.append(r["mid_aux"][2])

    def thr(s, y):
        s, y = np.array(s), np.array(y)
        o = np.argsort(-s, kind="stable")
        return float(s[o][np.argmax(np.cumsum(np.where(y[o], 1, -1)))])
    p = np.clip(s, 1e-3, 1 - 1e-3)
    m = LogisticRegression(max_iter=2000).fit(np.log(p / (1 - p))[:, None], np.array(y).astype(int))
    g = {"model": sys.argv[2], "threshold": thr(s, y), "threshold_mid_aux": thr(sm, ym), "coef": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0])}
    json.dump(g, open(os.path.join(R.HERE, "demo_gate.json"), "w"), indent=1)
    print(g)
