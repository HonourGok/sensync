"""Dataset: IR, RGB (native or warped onto the IR grid) and CenterNet targets."""
import math
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from common import IR_H, IR_W, RGB_H, RGB_W

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
STRIDE = 4
MODES = ("ir", "rgb", "rgbw", "early", "mid")   # rgb = native RGB image; rgbw = RGB warped onto the IR grid


class Alignment:
    """Map (RGB 960x540 px -> IR px) + per-frame residual offset, from align_label.json or align_selfcal.json."""

    def __init__(self, d):
        self.maps = {k: np.array(v["matrix"], float) for k, v in d["maps"].items()}
        self.offsets = {k: np.array(v, float) for k, v in d["offsets"].items()}
        self.stride_of = d.get("offset_frame_stride", {})   # offsets stored per kept frame (selfcal) or per frame

    def matrix(self, seq, frame, extra=(0.0, 0.0)):
        M = self.maps.get(seq)
        if M is None:
            M = self.maps[seq[:15]]
        off = np.zeros(2)
        if seq in self.offsets and len(self.offsets[seq]):
            k = frame // self.stride_of.get(seq, 1)
            off = self.offsets[seq][min(k, len(self.offsets[seq]) - 1)]
            off = np.nan_to_num(off)
        T = np.eye(3)
        T[:2, 2] = off + np.asarray(extra)
        return T @ M


def gaussian_radius(h, w, min_overlap=0.7):
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(hm, cx, cy, r):
    d = 2 * r + 1
    sigma = d / 6
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    H, W = hm.shape
    l, ri, t, b = min(cx, r), min(W - cx, r + 1), min(cy, r), min(H - cy, r + 1)
    if l + ri <= 0 or t + b <= 0:
        return
    np.maximum(hm[cy - t:cy + b, cx - l:cx + ri], g[r - t:r + b, r - l:r + ri], out=hm[cy - t:cy + b, cx - l:cx + ri])


def make_target(box, H, W):
    """box (x,y,w,h) in input px or None -> CenterNet target at stride 4."""
    h, w = H // STRIDE, W // STRIDE
    hm = np.zeros((h, w), np.float32)
    wh = np.zeros(2, np.float32)
    reg = np.zeros(2, np.float32)
    ind, mask = 0, 0.0
    if box is not None:
        x, y, bw, bh = box
        cx, cy = (x + bw / 2) / STRIDE, (y + bh / 2) / STRIDE
        if 0 <= cx < w and 0 <= cy < h and bw > 1 and bh > 1:
            ci, cj = int(cx), int(cy)
            r = max(1, int(gaussian_radius(bh / STRIDE, bw / STRIDE)))
            draw_gaussian(hm, ci, cj, r)
            wh[:] = (bw / STRIDE, bh / STRIDE)
            reg[:] = (cx - ci, cy - cj)
            ind, mask = cj * w + ci, 1.0
    return {"hm": hm[None], "wh": wh, "reg": reg, "ind": np.int64(ind), "mask": np.float32(mask)}


def _norm(img_rgb_u8):
    return ((img_rgb_u8.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def _jitter(img, rng):
    a = rng.uniform(0.7, 1.3)
    b = rng.uniform(-25, 25)
    return cv2.convertScaleAbs(img, alpha=a, beta=b)


class FrameSet(Dataset):
    def __init__(self, data_dir, rows, mode, align=None, train=False, misalign_px=0.0, mod_drop=0.0,
                 extra_shift=None, seed=0):
        assert mode in MODES
        self.d, self.rows, self.mode, self.align, self.train = data_dir, rows, mode, align, train
        self.misalign_px, self.mod_drop = misalign_px, mod_drop
        self.extra_shift = extra_shift        # (rows,2) fixed test-time shift for the robustness experiment
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def _load(self, r):
        p = f"{self.d}/frames/{r['seq']}/{r['frame']:04d}"
        ir = cv2.imread(p + "_ir.jpg", cv2.IMREAD_GRAYSCALE)
        rgb = None
        if self.mode != "ir":
            rgb = cv2.cvtColor(cv2.imread(p + "_rgb.jpg"), cv2.COLOR_BGR2RGB)
        return ir, rgb

    def __getitem__(self, i):
        r = self.rows[i]
        rng = np.random.default_rng(None if self.train else self.seed + i)
        ir, rgb = self._load(r)
        if self.mode == "rgb":                                   # native RGB frame, its own labels
            img, box = rgb, r["rgb_box"]
            H, W = RGB_H + 4, RGB_W                              # pad 540 -> 544 (divisible by 32... 544=17*32)
            img = cv2.copyMakeBorder(img, 0, 4, 0, 0, cv2.BORDER_CONSTANT, value=0)
            imgs = {"rgb": img}
        else:
            H, W = IR_H, IR_W
            box = r["ir_box"]
            imgs = {"ir": cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)}
            if self.mode in ("rgbw", "early", "mid"):
                extra = np.zeros(2)
                if self.train and self.misalign_px > 0:
                    ang, rad = rng.uniform(0, 2 * np.pi), self.misalign_px * np.sqrt(rng.uniform())
                    extra = rad * np.array([np.cos(ang), np.sin(ang)])
                if self.extra_shift is not None:
                    extra = self.extra_shift[i]
                M = self.align.matrix(r["seq"], r["frame"], extra)
                imgs["rgb"] = cv2.warpPerspective(rgb, M, (IR_W, IR_H), flags=cv2.INTER_LINEAR)
            if self.mode == "rgbw":
                imgs = {"rgb": imgs["rgb"]}
        box = None if box is None else np.array(box, float)
        if self.train:                                            # same geometric aug for all modalities
            s = rng.uniform(0.75, 1.3)
            tx, ty = rng.uniform(-0.15, 0.15) * W, rng.uniform(-0.15, 0.15) * H
            flip = rng.random() < 0.5
            A = np.array([[s, 0, (1 - s) * W / 2 + tx], [0, s, (1 - s) * H / 2 + ty]])
            if flip:
                A = np.array([[-1, 0, W - 1], [0, 1, 0]]) @ np.vstack([A, [0, 0, 1]])
            for k in imgs:
                imgs[k] = _jitter(cv2.warpAffine(imgs[k], A, (W, H), flags=cv2.INTER_LINEAR), rng)
            if box is not None:
                c = np.array([[box[0], box[1]], [box[0] + box[2], box[1] + box[3]]])
                c = c @ A[:, :2].T + A[:, 2]
                x0, x1 = sorted(c[:, 0])
                y0, y1 = sorted(c[:, 1])
                x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
                box = np.array([x0, y0, x1 - x0, y1 - y0]) if (x1 - x0 > 2 and y1 - y0 > 2) else None
            if self.mode in ("early", "mid") and self.mod_drop > 0 and rng.random() < self.mod_drop:
                k = "ir" if rng.random() < 0.5 else "rgb"
                imgs[k] = np.zeros_like(imgs[k])
        out = make_target(None if box is None else box, H, W)
        if self.mode == "early":
            x = np.concatenate([_norm(imgs["rgb"]), _norm(imgs["ir"])[:1]], 0)    # RGB + one IR channel
            out["x"] = x
        elif self.mode == "mid":
            out["x"] = _norm(imgs["ir"])
            out["x2"] = _norm(imgs["rgb"])
        else:
            out["x"] = _norm(next(iter(imgs.values())))
        out["idx"] = i
        return {k: torch.as_tensor(v) for k, v in out.items()}
