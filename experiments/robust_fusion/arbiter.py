"""Sensor health + calibrated arbitration between the three detectors.

health : how far a sensor's image statistics leave the range seen on healthy frames (no fault examples needed) + frozen flag
recalib: if RGB and IR detections disagree by a steady offset, the calibration is corrected from the past few frames only
veto   : a dead sensor cannot support any claim, so every expert that uses it is excluded (rule, not learned)
arbiter: P(candidate is on the target) per expert -> output the most probable one, or nothing if P < 0.5
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "antiuav_fusion"))
from common import RGB_H, RGB_W  # noqa: E402
from corrupt import shift_matrix  # noqa: E402
from infer import map_boxes  # noqa: E402

EXPERTS = ("ir", "rgb", "mid_aux")
HIT_PX = 10.0
USE = [1, 2, 3]                      # std, sharpness, noise; brightness itself is not a fault (day/night)


class Health:
    def fit(self, stats):                                   # stats of healthy frames, (n,5)
        s = np.asarray(stats)[:, USE]
        self.lo, self.hi = np.percentile(s, [1, 99], axis=0)
        self.w = np.maximum(self.hi - self.lo, [10.0, 0.5, 0.2])
        return self

    def __call__(self, s):
        """(deviation in units of the healthy range, dead 0/1). Dead = frozen (no pixel changes) or no signal (black, flat)."""
        x = np.asarray(s)
        d = np.maximum(np.maximum(self.lo - x[USE], x[USE] - self.hi), 0) / self.w
        return float(min(d.max(), 5.0)), float(x[4] < 0.05 or (x[0] < 10 and x[1] < 5))


def ctr(b):
    return np.asarray(b[:2]) + np.asarray(b[2:4]) / 2


class Recalibrator:
    """Causal translation correction of the RGB->IR map from past detection pairs of one sequence."""

    def __init__(self, window=5, min_pairs=3, min_px=0.0, spread_px=12.0):
        self.w, self.n, self.min_px, self.spread = window, min_pairs, min_px, spread_px
        self.hist, self.offset = [], np.zeros(2)

    def update(self, ir_box, rgb_mapped_box, ok):
        if ok and ir_box[4] > 0.3 and rgb_mapped_box[4] > 0.3:
            self.hist = (self.hist + [ctr(ir_box) - ctr(rgb_mapped_box)])[-self.w:]
        if len(self.hist) >= self.n:
            h = np.array(self.hist)
            m = np.median(h, 0)
            if np.median(np.linalg.norm(h - m, axis=1)) < self.spread:
                self.offset = m if np.linalg.norm(m) > self.min_px else np.zeros(2)


def candidates(recs, static_maps, health_ir, health_rgb, size_ratio=1.0, recalib=True, fault=""):
    """Per frame: boxes of the experts on the IR grid and the arbiter's features. recs: time-ordered cache of one fault."""
    out, cal, seq = [], None, None
    for r in recs:
        if r["row"]["seq"] != seq:
            seq, cal = r["row"]["seq"], Recalibrator()
        hi, hr = health_ir(r["s_ir"]), health_rgb(r["s_rgb"])
        raw = map_boxes(static_maps(r["row"]["seq"]), r["rgb"][:1])[0]
        c = ctr(raw)
        wh = raw[2:4] * size_ratio
        raw = np.array([*(c - wh / 2), *wh, raw[4]])
        rgb = raw.copy()
        if recalib:
            rgb[:2] += cal.offset
            cal.update(r["ir"][0], raw, hi[0] < 0.5 and hr[0] < 0.5 and not hi[1] and not hr[1])
        inv = np.linalg.inv(r["M"])                       # the fused model saw RGB through M: its boxes go back the same way
        own = {"ir": map_boxes(inv, r["ir"][:1])[0], "rgb": r["rgb"][0], "mid_aux": map_boxes(inv, r["mid_aux"][:1])[0]}
        gt_rgb = r["row"]["rgb_box"]
        if gt_rgb is not None and fault == "rgb_shift":   # the label moves with the knocked camera
            gt_rgb = [*(shift_matrix(RGB_W, RGB_H) @ [*ctr(gt_rgb), 1.0] - np.array(gt_rgb[2:]) / 2), *gt_rgb[2:]]
        b = {"ir": r["ir"][0], "rgb": rgb, "mid_aux": r["mid_aux"][0]}
        out.append({"box": b, "health": (*hi, *hr), "gt": r["row"]["ir_box"], "gt_rgb": gt_rgb, "box_rgb": own,
                    "scale": float(np.sqrt(abs(np.linalg.det(np.asarray(r["M"])[:2, :2])))), "seq": seq, "split": r["row"]["split"],
                    "off": cal.offset.copy()})
    return out


def features(f, e, use_health=True):
    lg = lambda p: float(np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3))))  # noqa: E731
    b, x = f["box"], [lg(f["box"][e][4])]
    for o in EXPERTS:
        if o != e:
            if f["health"][1 if o != "rgb" else 3] or (o == "mid_aux" and f["health"][3]):
                x += [0.0, 0.0, 0.0]                     # partner relies on a dead sensor: no evidence either way
                continue
            near = np.linalg.norm(ctr(b[o]) - ctr(b[e])) < HIT_PX
            x += [lg(b[o][4]), float(near), float(near) * lg(b[o][4])]
    if use_health:
        x += list(f["health"])
    return x


def hit(box, gt):
    return gt is not None and np.linalg.norm(ctr(box) - ctr(gt)) <= HIT_PX


def located(f, e):
    """Target located in at least one camera: within HIT_PX on the IR image, or the same tolerance (scaled) on the RGB
    image. Same rule for every method. A dead camera has no meaningful image frame, so one frame alone cannot judge."""
    return hit(f["box"][e], f["gt"]) or (
        f["gt_rgb"] is not None and np.linalg.norm(ctr(f["box_rgb"][e]) - ctr(f["gt_rgb"])) <= HIT_PX / f["scale"])


class Arbiter:
    def __init__(self, use_health=True, veto=True):
        self.h, self.veto = use_health, veto

    def allowed(self, f):
        _, dead_ir, _, dead_rgb = f["health"]
        if not self.veto or not (dead_ir or dead_rgb):
            return EXPERTS
        return () if dead_ir and dead_rgb else (("rgb",) if dead_ir else ("ir",))

    def fit(self, frames):
        self.m = {}
        for e in EXPERTS:
            use = [f for f in frames if e in self.allowed(f)]
            X = np.array([features(f, e, self.h) for f in use])
            y = np.array([located(f, e) for f in use]).astype(int)
            sc = StandardScaler().fit(X)
            self.m[e] = (sc, LogisticRegression(max_iter=2000).fit(sc.transform(X), y))
        return self

    def __call__(self, f):
        p = {e: float(m.predict_proba(sc.transform([features(f, e, self.h)]))[0, 1]) for e, (sc, m) in self.m.items() if e in self.allowed(f)}
        if not p:
            return "none", 0.0
        e = max(p, key=p.get)
        return e, p[e]


class HealthGate:
    """Final method. Dead sensors are vetoed by rule, then the detector with the highest score wins. Only the confidence is
    learned: P(located) from the winning score and how many other live detectors point at the same place."""

    def __init__(self, veto=True):
        self.rule = Arbiter(veto=veto)

    def pick(self, f):
        a = self.rule.allowed(f)
        if not a:
            return "none", [0.0, 0.0]
        e = max(a, key=lambda k: f["box"][k][4])
        n = sum(np.linalg.norm(ctr(f["box"][o]) - ctr(f["box"][e])) < 2 * HIT_PX for o in a if o != e)
        s = float(np.clip(f["box"][e][4], 1e-3, 1 - 1e-3))
        return e, [np.log(s / (1 - s)), float(n)]

    def fit(self, frames):
        P = [(f, *self.pick(f)) for f in frames]
        P = [(x, located(f, e)) for f, e, x in P if e != "none"]
        self.m = LogisticRegression(max_iter=2000).fit(np.array([x for x, _ in P]), np.array([y for _, y in P]).astype(int))
        return self

    def __call__(self, f):
        e, x = self.pick(f)
        return (e, 0.0) if e == "none" else (e, float(self.m.predict_proba([x])[0, 1]))
