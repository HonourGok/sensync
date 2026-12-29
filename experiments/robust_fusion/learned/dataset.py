"""Paired frames with training faults or one fixed test fault."""
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from faults import FAMILIES, knock, test_fault, train_fault
from common import IR_H, IR_W, RGB_H, RGB_W
from corrupt import shift_matrix
from data import _norm, make_target
from run_experts import image_stats

S_MEAN, S_STD = np.array([90, 40, 6, 0.3, 2.5], np.float32), np.array([50, 25, 2, 0.8, 1.5], np.float32)


def warp_box(b, M):
    b = np.asarray(b, float)
    c = np.array([[b[0], b[1]], [b[0] + b[2], b[1]], [b[0], b[1] + b[3]], [b[0] + b[2], b[1] + b[3]]])
    q = np.column_stack([c, np.ones(4)]) @ M.T
    q = q[:, :2] / q[:, 2:3]
    return np.array([*q.min(0), *np.ptp(q, 0)])


class Pairs(Dataset):
    def __init__(self, prep, rows, maps, train=False, fault="clean", offsets=None, p_fault=0.6):
        self.d, self.rows, self.maps, self.train, self.fault, self.off = prep, rows, maps, train, fault, offsets
        self.p = p_fault
        self.by = {}
        for r in rows:
            self.by.setdefault(r["seq"], []).append(r["frame"])

    def __len__(self):
        return len(self.rows)

    def read(self, seq, f):
        p = f"{self.d}/frames/{seq}/{f:04d}"
        return cv2.imread(p + "_ir.jpg", 0), cv2.imread(p + "_rgb.jpg")

    def pair(self, seq, f):
        """(frame, neighbouring frame) of both cameras; the neighbour only serves the change statistic."""
        a = self.read(seq, f)
        g = f - 1 if f and os.path.exists(f"{self.d}/frames/{seq}/{f - 1:04d}_ir.jpg") else None
        b = self.read(seq, g) if g is not None else tuple(np.roll(x, 1, 1) for x in a)
        return [list(a), list(b)]

    def static(self, seq):
        m = self.maps.get(seq)
        return np.array(self.maps[seq[:15]] if m is None else m, float)

    def __getitem__(self, i):
        r = self.rows[i]
        seq, f = r["seq"], r["frame"]
        rng = np.random.default_rng(None if self.train else 1000 + i)
        cur, prv = self.pair(seq, f)
        q, K = [1.0, 1.0], np.eye(3)                              # usable quality of (ir, rgb); RGB camera displacement
        if self.train:
            K = knock(rng, RGB_W, RGB_H, rng.random() < 0.2)
            if rng.random() < self.p:
                s = int(rng.random() < 0.4)                       # IR a little more often: the network leans on it
                fam, sev = FAMILIES[rng.integers(len(FAMILIES))], rng.uniform(0.15, 1.0)
                if fam == "freeze":
                    far = [g for g in self.by[seq] if abs(g - f) >= 20]
                    if far:
                        cur[s] = self.read(seq, far[rng.integers(len(far))])[s]
                        prv[s], q[s] = cur[s], 0.0
                else:
                    cur[s], q[s] = train_fault(cur[s], fam, sev, rng)
                    prv[s] = train_fault(prv[s], fam, sev, rng)[0]
        elif self.fault.endswith("freeze"):
            s = 0 if self.fault[:2] == "ir" else 1
            k = self.by[seq][len(self.by[seq]) // 4]
            if f > k:
                cur[s] = self.read(seq, k)[s]
                prv[s] = cur[s]
        elif self.fault != "clean":
            cur = list(test_fault(self.fault, *cur, 2 * i))
            prv = list(test_fault(self.fault, *prv, 2 * i + 1))
            if self.fault == "rgb_shift":
                K = np.vstack([shift_matrix(RGB_W, RGB_H), [0, 0, 1]])
        stats = np.stack([(np.array(image_stats(c, p), np.float32) - S_MEAN) / S_STD for c, p in zip(cur, prv)])
        M = self.static(seq)
        pre = M @ K if self.train else M                          # test images were already displaced by the fault
        box = None if r["ir_box"] is None else np.array(r["ir_box"], float)
        boxr = None if r["rgb_box"] is None else warp_box(r["rgb_box"], M @ K)
        A = np.eye(3)
        if self.train:                                            # shared zoom / translation / flip
            s = rng.uniform(0.75, 1.35)
            A = np.array([[s, 0, (1 - s) * IR_W / 2 + rng.uniform(-.15, .15) * IR_W],
                          [0, s, (1 - s) * IR_H / 2 + rng.uniform(-.15, .15) * IR_H], [0, 0, 1]])
            if rng.random() < 0.5:
                A = np.array([[-1, 0, IR_W - 1], [0, 1, 0], [0, 0, 1.0]]) @ A
            box, boxr = [None if b is None else warp_box(b, A) for b in (box, boxr)]
        ir = cv2.warpPerspective(cur[0], A, (IR_W, IR_H)) if self.train else cur[0]
        rgbw = cv2.warpPerspective(cur[1], A @ pre, (IR_W, IR_H), flags=cv2.INTER_LINEAR)
        gray = lambda g: _norm(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))  # noqa: E731
        col = lambda c: _norm(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))  # noqa: E731
        out = {"x": gray(ir), "x2": col(rgbw), "stats": stats, "q": np.array(q, np.float32), "idx": i}
        nan = np.full(4, np.nan)
        if self.train:
            out.update({f"i_{k}": v for k, v in make_target(box, IR_H, IR_W).items()})
            out.update({f"r_{k}": v for k, v in make_target(boxr, IR_H, IR_W).items()})
            fl, ok = np.zeros(2, np.float32), 0.0                  # displacement label at the target, stride-16 cells
            if out["i_mask"] and out["r_mask"] and min(q) > 0.3:
                fl[:] = ((boxr[:2] + boxr[2:] / 2) - (box[:2] + box[2:] / 2)) / 16
                ok = float(np.abs(fl).max() < 5)
            out["fl"], out["fl_ok"] = fl, np.float32(ok)
        else:
            out["box_ir"], out["box_rgb"] = [nan if b is None else b for b in (box, boxr)]
            out["raw"] = np.nan_to_num(stats * S_STD + S_MEAN)
            out["M"] = M
            out["xn"] = col(cv2.copyMakeBorder(cur[1], 0, 4, 0, 0, cv2.BORDER_CONSTANT, value=0))
            T = np.eye(3)                                         # published alignment of mid_aux: map + frame offset
            if self.off and len(self.off.get(seq, [])):
                o = self.off[seq]
                T[:2, 2] = np.nan_to_num(np.array(o[min(f // 3, len(o) - 1)], float))
            out["x2_off"] = col(cv2.warpPerspective(cur[1], T @ M, (IR_W, IR_H), flags=cv2.INTER_LINEAR))
        return {k: torch.as_tensor(np.asarray(v)) for k, v in out.items()}


def load_maps(path):
    d = json.load(open(path))
    return {k: v["matrix"] for k, v in d["maps"].items()}, d["offsets"]
