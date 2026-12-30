"""Everything a flight gives to the tracker, in the Leica frame, using only what the other flights taught (transforms, clock lags, reliability model)."""
import csv
import glob
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import calib
from radar import load

FLIGHTS = ["Avata", "M300", "Mavic2", "Mavic3", "Pham4"]
S3D = ["avia", "mid", "radar"]
SENSORS = S3D + ["cam"]
FILE = {"avia": "livox_avia", "mid": "lidar_360", "radar": "radar"}
HERE = os.path.dirname(os.path.abspath(__file__))
YAW0 = {"avia": 162.0, "mid": 162.0, "radar": 162.0}


class Cam:
    """Fisheye model of the left camera (omni + radtan), Leica -> pixel."""

    def __init__(self, git, skip):
        txt = open(glob.glob(f"{git}/calibration/fisheye/left/*.yaml")[0]).read()

        def num(k):
            return [float(x) for x in txt.split(k + ": [")[1].split("]")[0].split(",")]
        self.xi, *self.K = num("intrinsics")
        self.D = num("distortion_coeffs")
        c = json.load(open(f"{HERE}/../mmaud_v1/cam_calib.json"))
        p = np.array([c[s]["p"] for s in c if s != skip])
        self.R, self.t = Rot.from_rotvec(p[:, :3]).mean().as_matrix(), np.median(p[:, 3:6], 0)

    def __call__(self, X):
        P = np.atleast_2d(X) @ self.R.T + self.t
        s = P / np.linalg.norm(P, axis=1, keepdims=True)
        z = s[:, 2] + self.xi
        x, y = s[:, 0] / z, s[:, 1] / z
        k1, k2, p1, p2 = self.D
        r2 = x * x + y * y
        d = 1 + k1 * r2 + k2 * r2 * r2
        u = self.K[0] * (x * d + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + self.K[2]
        v = self.K[1] * (y * d + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + self.K[3]
        return np.c_[u, v]

    def center(self):
        return -self.R.T @ self.t


def raw(w, k, s):
    z = np.load(f"{w}/{FILE[k]}_{s}.npz")
    n = len(z["t"])
    return {"t": z["t"], "xyz": z["xyz"].astype(float), "n": z["n"].astype(float), "size": z["size"] if "size" in z else np.zeros((n, 3))}


def truth(d, s):
    T, G = load(f"{d}/{s}/ground_truth")
    return T, np.array([g.ravel()[:3] for g in G])


def camera(s):
    r = [x for x in csv.DictReader(open(f"{HERE}/../mmaud_v1/track_{s}.csv")) if x["img_u"]]
    return np.array([float(x["t_leica"]) for x in r]), np.array([[float(x["img_u"]), float(x["img_v"])] for x in r])


def features(k, c):
    """What a candidate looks like by itself and against the same sensor's last second. No absolute position, so no flight path can be learned."""
    t, x, n = c["t"], c["xyz"], c["n"]
    r = np.linalg.norm(x, axis=1)
    m = len(t)
    first, start = np.searchsorted(t, t), np.searchsorted(t, t - 1.0)
    end = np.searchsorted(t, t, side="right")
    near = np.full(m, 9.0)
    for i in range(m):
        if start[i] < first[i]:
            near[i] = min(9.0, np.linalg.norm(x[start[i]:first[i]] - x[i], axis=1).min())
    z = np.sort(c["size"], axis=1)
    return np.c_[np.full(m, S3D.index(k)), np.log(n), z, r, np.degrees(np.arcsin(np.clip(x[:, 2] / np.maximum(r, 1e-6), -1, 1))),
                 np.arange(m) - first, end - first, near]


class Teacher:
    """Learned on every flight but one: transforms, lags, and a model that says how far to trust a candidate."""

    def __init__(self, w, d, skip):
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        fl = [s for s in FLIGHTS if s != skip]
        self.cal, X, Y, E = {}, [], [], []
        gt = {s: truth(d, s) for s in fl}
        for k in S3D:
            c = {s: raw(w, k, s) for s in fl}
            self.cal[k] = b = calib.fit([(c[s]["t"], c[s]["xyz"], *gt[s]) for s in fl], YAW0[k])
            for s in fl:
                g, ok = calib.gt_at(*gt[s], c[s]["t"] - b["lag"])
                e = np.linalg.norm(c[s]["xyz"] @ b["R"].T + b["t"] - g, axis=1)
                X.append(features(k, c[s])[ok]), Y.append(e[ok] < 1.0), E.append(e[ok])
        X, Y, E = np.concatenate(X), np.concatenate(Y), np.concatenate(E)
        kw = {"max_depth": 3, "max_iter": 80, "learning_rate": 0.08, "random_state": 0}
        self.p = HistGradientBoostingClassifier(**kw).fit(X, Y)
        self.s = HistGradientBoostingRegressor(**kw).fit(X[Y], np.log(np.maximum(E[Y], 0.02)))
        self.base = {k: float(Y[X[:, 0] == i].mean()) for i, k in enumerate(S3D)}

    def apply(self, k, c):
        b = self.cal[k]
        o = {"t": c["t"] - b["lag"], "z": c["xyz"] @ b["R"].T + b["t"], "n": c["n"]}
        if len(c["t"]):
            f = features(k, c)
            o["p"] = np.clip(self.p.predict_proba(f)[:, 1], 0.01, 0.99)
            o["s"] = np.clip(np.exp(self.s.predict(f)) * 1.2, 0.08, 0.8)     # typical 3D error -> a safe per-axis sigma
        else:
            o["p"] = o["s"] = np.zeros(0)
        return o


def flight(w, d, s, teacher):
    """Measurements before any fault: 3D sensors in their own frame (raw), camera in pixels, ground truth."""
    m = {k: raw(w, k, s) for k in S3D}
    t, uv = camera(s)
    m["cam"] = {"t": t, "uv": uv}
    return m, truth(d, s)


FAULTS = ["dropout", "freeze", "clock", "shift", "turn", "ghosts"]


def break_sensor(m, k, fault, t0, seed=0):
    """Damage sensor k from time t0 (its own clock) on. Works on raw measurements, before calibration and reliability."""
    c = {a: np.array(b) for a, b in m[k].items()}
    x = "uv" if k == "cam" else "xyz"
    a = c["t"] >= t0
    g = np.random.default_rng(seed)
    if fault == "dropout":
        c = {q: v[~a] for q, v in c.items()}
    elif fault == "freeze" and a.any() and (~a).any():
        last = c["t"] == c["t"][~a][-1]
        times = np.unique(c["t"][a])
        n = last.sum()
        c = {q: np.concatenate([v[~a], np.repeat(times, n) if q == "t" else np.concatenate([v[last]] * len(times))]) for q, v in c.items()}
    elif fault == "clock":
        c["t"][a] += 0.5
    elif fault == "shift":
        c[x][a] += np.array([60.0, 40.0]) if k == "cam" else np.array([1.2, -0.6, 0.67])
    elif fault == "turn":
        if k == "cam":
            q = np.radians(5)
            c[x][a] = (c[x][a] - [640, 480]) @ np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]).T + [640, 480] + [80, 0]
        else:
            c[x][a] = c[x][a] @ Rot.from_euler("xz", [4, 3], degrees=True).as_matrix().T
    elif fault == "ghosts" and a.any():
        times = np.repeat(np.unique(c["t"][a]), 1 if k == "cam" else 3)
        i = g.integers(0, a.sum(), len(times))          # looks like a real candidate of this sensor, sits somewhere else
        add = {q: v[a][i] for q, v in c.items()}
        add["t"] = times
        add[x] = g.uniform([0, 0], [1280, 960], (len(times), 2)) if k == "cam" else g.uniform([-8, -8, 1], [8, 8, 19], (len(times), 3))
        if k == "cam":
            half = g.random(len(times)) < 0.5            # the camera reports one point per picture: half of them are wrong
            keep = ~np.isin(c["t"], times[half])
            c = {q: v[keep] for q, v in c.items()}
            add = {q: v[half] for q, v in add.items()}
        c = {q: np.concatenate([v, add[q]]) for q, v in c.items()}
    o = np.argsort(c["t"], kind="stable")
    return {**m, k: {q: v[o] for q, v in c.items()}}
