"""Dataset: IR, RGB (native or warped onto the IR grid) and CenterNet targets."""
import math
import os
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


class FrameSet(Dataset):
    def __init__(self, data_dir, rows, mode, align=None, train=False, misalign_px=0.0, mod_drop=0.0,
                 extra_shift=None, seed=0, temporal=False, aux=False):
        assert mode in MODES
        self.d, self.rows, self.mode, self.align, self.train = data_dir, rows, mode, align, train
        self.misalign_px, self.mod_drop = misalign_px, mod_drop
        self.extra_shift = extra_shift        # (rows,2) fixed test-time shift for the robustness experiment
        self.seed = seed
        self.temporal = temporal       # add frame t-1 of every sensor as 3 more channels
        self.aux = aux                 # extra target: RGB's own label carried through the same warp (mid only)

    def __len__(self):
        return len(self.rows)

    def _load(self, r, frame=None):
        f = r["frame"] if frame is None else frame
        p = f"{self.d}/frames/{r['seq']}/{f:04d}"
        if frame is not None and not os.path.exists(p + "_ir.jpg"):
            return self._load(r)                      # t-1 missing (first frame) -> repeat t
        ir = cv2.imread(p + "_ir.jpg", cv2.IMREAD_GRAYSCALE)
        if ir is None:
            return self._load(r)
        rgb = None
        if self.mode != "ir":
            rgb = cv2.cvtColor(cv2.imread(p + "_rgb.jpg"), cv2.COLOR_BGR2RGB)
        return ir, rgb

    def __getitem__(self, i):
        r = self.rows[i]
        rng = np.random.default_rng(None if self.train else self.seed + i)
        frames = [self._load(r)]
        if self.temporal:
            frames.append(self._load(r, max(r["frame"] - 1, 0)))
        aux_box = None
        if self.mode == "rgb":                                   # native RGB frame, its own labels
            H, W = RGB_H + 4, RGB_W
            box = r["rgb_box"]
            pad = lambda im: cv2.copyMakeBorder(im, 0, 4, 0, 0, cv2.BORDER_CONSTANT, value=0)  # noqa: E731
            imgs = {"rgb": [pad(f[1]) for f in frames]}
        else:
            H, W = IR_H, IR_W
            box = r["ir_box"]
            imgs = {"ir": [cv2.cvtColor(f[0], cv2.COLOR_GRAY2RGB) for f in frames]}
            if self.mode in ("rgbw", "early", "mid"):
                extra = np.zeros(2)
                if self.train and self.misalign_px > 0:
                    ang, rad = rng.uniform(0, 2 * np.pi), self.misalign_px * np.sqrt(rng.uniform())
                    extra = rad * np.array([np.cos(ang), np.sin(ang)])
                if self.extra_shift is not None:
                    extra = self.extra_shift[i]
                M = self.align.matrix(r["seq"], r["frame"], extra)
                imgs["rgb"] = [cv2.warpPerspective(f[1], M, (IR_W, IR_H), flags=cv2.INTER_LINEAR) for f in frames]
                if self.aux and r["rgb_box"] is not None:          # RGB label through the SAME warp as the image
                    b = np.array(r["rgb_box"], float)
                    c = np.array([[b[0], b[1]], [b[0] + b[2], b[1]], [b[0], b[1] + b[3]], [b[0] + b[2], b[1] + b[3]]])
                    q = np.column_stack([c, np.ones(4)]) @ M.T
                    q = q[:, :2] / q[:, 2:3]
                    aux_box = np.array([q[:, 0].min(), q[:, 1].min(), np.ptp(q[:, 0]), np.ptp(q[:, 1])])
            if self.mode == "rgbw":
                imgs = {"rgb": imgs["rgb"]}
        box = None if box is None else np.array(box, float)

        def aug_box(bx, A):
            if bx is None:
                return None
            c = np.array([[bx[0], bx[1]], [bx[0] + bx[2], bx[1] + bx[3]]]) @ A[:, :2].T + A[:, 2]
            x0, x1 = sorted(c[:, 0])
            y0, y1 = sorted(c[:, 1])
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
            return np.array([x0, y0, x1 - x0, y1 - y0]) if (x1 - x0 > 2 and y1 - y0 > 2) else None
        if self.train:                                            # same geometric aug for all images
            s = rng.uniform(0.75, 1.3)
            tx, ty = rng.uniform(-0.15, 0.15) * W, rng.uniform(-0.15, 0.15) * H
            A = np.array([[s, 0, (1 - s) * W / 2 + tx], [0, s, (1 - s) * H / 2 + ty]])
            if rng.random() < 0.5:
                A = np.array([[-1, 0, W - 1], [0, 1, 0]]) @ np.vstack([A, [0, 0, 1]])
            for k in imgs:
                a, b = rng.uniform(0.7, 1.3), rng.uniform(-25, 25)   # same photometric jitter for t and t-1
                imgs[k] = [cv2.convertScaleAbs(cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_LINEAR), alpha=a, beta=b)
                           for im in imgs[k]]
            box, aux_box = aug_box(box, A), aug_box(aux_box, A)
            if self.mode in ("early", "mid") and self.mod_drop > 0 and rng.random() < self.mod_drop:
                k = "ir" if rng.random() < 0.5 else "rgb"
                imgs[k] = [np.zeros_like(im) for im in imgs[k]]
                if k == "rgb":
                    aux_box = None
        out = make_target(box, H, W)
        if self.aux:
            out.update({"a_" + k: v for k, v in make_target(aux_box, H, W).items()})
        stack = lambda ims: np.concatenate([_norm(im) for im in ims], 0)  # noqa: E731
        if self.mode == "early":
            out["x"] = np.concatenate([_norm(im) for im in imgs["rgb"]] + [_norm(im)[:1] for im in imgs["ir"]], 0)
        elif self.mode == "mid":
            out["x"] = stack(imgs["ir"])
            out["x2"] = stack(imgs["rgb"])
        else:
            out["x"] = stack(next(iter(imgs.values())))
        out["idx"] = i
        return {k: torch.as_tensor(v) for k, v in out.items()}
