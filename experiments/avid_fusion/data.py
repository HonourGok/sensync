"""AVID pairs (RGB + IR, 320x256) with scene-disjoint folds, sensor faults and cross-scene target transplanting.

The class of a video is almost determined by where it was filmed (shortcut_test.py). Transplanting breaks that link: targets cut
from other training videos are added to a background, and the background's own targets are often removed.
Sensor layout: x[s] = 3 image channels + 1 channel of change since the previous frame; s = 0 RGB, 1 IR.
"""
import collections
import glob
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)                                   # the loader already runs in parallel processes
W, H, STRIDE = 320, 256, 4
SENSORS = ("rgb", "ir")
HERE = os.path.dirname(os.path.abspath(__file__))
SEEN = ("black", "noise", "blur", "freeze", "gain")
UNSEEN = ("stripe", "fog", "salt")


def boxes(path):
    """(class, cx, cy, w, h) in pixels; class 0 = bird, 1 = drone."""
    out = []
    for l in open(path):
        p = l.split()
        if len(p) >= 5:
            c, x, y, w, h = map(float, p[:5])
            out.append((int(c), x * W, y * H, w * W, h * H))
    return out


def fault(im, kind, rng, old=None, s=None):
    """im: HxWx3 uint8. s in [0,1] = severity."""
    s = rng.uniform(0.3, 1) if s is None else s
    f = im.astype(np.float32)
    if kind == "black":
        f = rng.normal(3, 2, im.shape)
    elif kind == "noise":
        f = f + rng.normal(0, 15 + 45 * s, im.shape)
    elif kind == "blur":
        f = cv2.GaussianBlur(f, (0, 0), 1 + 4 * s)
    elif kind == "freeze":
        f = (im if old is None else old).astype(np.float32)
    elif kind == "gain":
        f = f * (1 - 0.8 * s) if rng.random() < 0.5 else f * (1 + 2 * s)
    elif kind == "stripe":
        f = f + rng.normal(0, 10 + 30 * s, (1, im.shape[1], 1))
    elif kind == "fog":
        f = f * (1 - 0.85 * s) + 200 * 0.85 * s
    elif kind == "salt":
        m = rng.random(im.shape[:2])
        f[m < 0.04 * s] = 0
        f[m > 1 - 0.04 * s] = 255
    return np.clip(f, 0, 255).astype(np.uint8)


def erase(im, bx, pad=5):
    """Paint targets over with their surroundings (only the neighbourhood is processed, inpainting whole pictures is slow)."""
    im = im.copy()
    for _, x, y, w, h in bx:
        x0, y0, x1, y1 = int(x - w / 2 - pad), int(y - h / 2 - pad), int(x + w / 2 + pad), int(y + h / 2 + pad)
        u, v = max(x0 - 8, 0), max(y0 - 8, 0)
        r = im[v:y1 + 9, u:x1 + 9]
        m = np.zeros(r.shape[:2], np.uint8)
        cv2.rectangle(m, (x0 - u, y0 - v), (x1 - u, y1 - v), 255, -1)
        im[v:y1 + 9, u:x1 + 9] = cv2.inpaint(r, m, 3, cv2.INPAINT_TELEA)
    return im


class Avid(Dataset):
    def __init__(self, root, folds, train, step=1, transplant=0.7, faults=0.5, drop=0.15, seed=0):
        meta = json.load(open(f"{HERE}/folds.json"))
        self.root, self.train, self.transplant, self.faults, self.drop, self.seed = root, train, transplant, faults, drop, seed
        self.items, self.by_class = [], collections.defaultdict(lambda: collections.defaultdict(list))
        for v in sorted(meta):
            if meta[v]["fold"] in folds:
                for p in sorted(glob.glob(f"{root}/labels/{v}/*.txt"))[::step]:
                    self.by_class[int("DRONE" in v)][v].append(len(self.items))
                    self.items.append((v, int(os.path.basename(p)[:-4])))
        self.epoch, self.condition = 0, None          # condition = (sensor or "both", fault) for testing

    def __len__(self):
        return len(self.items)

    def read(self, i):
        v, n = self.items[i]
        ims = {s: cv2.imread(f"{self.root}/images/{s}/{v}/{n:06d}.jpg") for s in SENSORS}
        prev = {}
        for s in SENSORS:
            q = f"{self.root}/images/{s}/{v}/{n - 1:06d}.jpg"
            prev[s] = cv2.imread(q) if os.path.exists(q) else ims[s]
        return ims, prev, boxes(f"{self.root}/labels/{v}/{n:06d}.txt")

    def donor(self, rng):
        """Residual (target minus its erased background) of a random target; class first, then video, then frame."""
        c = self.by_class[int(rng.integers(2))]
        v = list(c)[rng.integers(len(c))]
        ims, prev, bx = self.read(int(rng.choice(c[v])))
        if not bx:
            return None
        b = bx[rng.integers(len(bx))]
        x0, y0 = int(b[1] - b[3] / 2 - 4), int(b[2] - b[4] / 2 - 4)
        x1, y1 = int(b[1] + b[3] / 2 + 5), int(b[2] + b[4] / 2 + 5)
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            return None
        ring = [np.r_[ims[s][y0:y1, x0:x1][[0, -1]].reshape(-1, 3), ims[s][y0:y1, x0:x1][:, [0, -1]].reshape(-1, 3)].std(0).max() for s in SENSORS]
        if max(ring) > 10:                             # target in front of trees or in a distorted frame: cannot be cut out cleanly
            return None
        r = {}
        for s in SENSORS:
            d = [a[s].astype(np.float32) - erase(a[s], [b]).astype(np.float32) for a in (ims, prev)]
            r[s] = [q[y0:y1, x0:x1] for q in d]
        return b, r

    def paste(self, ims, prev, bx, rng):
        d = self.donor(rng)
        if d is None:
            return bx
        (c, _, _, w, h), r = d
        ph, pw = r["rgb"][0].shape[:2]
        x0, y0 = int(rng.integers(0, W - pw)), int(rng.integers(0, int(H * 0.75) - ph))
        flip = rng.random() < 0.5
        for s in SENSORS:
            for im, q in zip((ims, prev), r[s]):
                q = q[:, ::-1] if flip else q
                im[s][y0:y0 + ph, x0:x0 + pw] = np.clip(im[s][y0:y0 + ph, x0:x0 + pw] + q, 0, 255)
        return bx + [(c, x0 + pw / 2, y0 + ph / 2, w, h)]

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch if self.train else 0, i))
        ims, prev, bx = self.read(i)
        present = np.ones(2, np.float32)
        kinds = {"rgb": None, "ir": None}
        if self.train:
            if rng.random() < self.transplant:
                if rng.random() < 0.7 and bx:
                    ims, prev, bx = {s: erase(ims[s], bx) for s in SENSORS}, {s: erase(prev[s], bx) for s in SENSORS}, []
                for _ in range(int(rng.integers(1, 4))):
                    bx = self.paste(ims, prev, bx, rng)
            if rng.random() < self.faults:
                kinds[SENSORS[rng.integers(2)]] = SEEN[rng.integers(len(SEEN))]
            if rng.random() < self.drop:
                present[rng.integers(2)] = 0
        elif self.condition:
            for s in SENSORS:
                if self.condition[0] in (s, "both"):
                    kinds[s] = self.condition[1]
            for k, s in enumerate(SENSORS):
                if kinds[s] == "missing":
                    kinds[s], present[k] = None, 0
        bad = np.array([kinds[s] is not None for s in SENSORS], np.float32)
        x = []
        for s in SENSORS:
            a, b = ims[s], prev[s]
            if kinds[s] == "freeze":                   # both frames are the same old picture
                j = max(0, i - 15) if self.items[max(0, i - 15)][0] == self.items[i][0] else i
                a = b = self.read(j)[0][s]
            elif kinds[s]:
                a, b = fault(a, kinds[s], rng), fault(b, kinds[s], rng)
            d = cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
            x.append(np.dstack([a[..., ::-1], d]))
        x = np.stack(x)
        if self.train and rng.random() < 0.5:
            x = x[:, :, ::-1]
            bx = [(c, W - cx, cy, w, h) for c, cx, cy, w, h in bx]
        x = torch.from_numpy(x.copy()).permute(0, 3, 1, 2).float() / 255
        hw, hh = W // STRIDE, H // STRIDE
        hm, reg, mask = np.zeros((2, hh, hw), np.float32), np.zeros((4, hh, hw), np.float32), np.zeros((hh, hw), np.float32)
        gt = np.full((8, 5), -1, np.float32)
        yy, xx = np.mgrid[:hh, :hw]
        for k, (c, cx, cy, w, h) in enumerate(bx[:8]):
            u, v = cx / STRIDE, cy / STRIDE
            iu, iv = int(np.clip(u, 0, hw - 1)), int(np.clip(v, 0, hh - 1))
            sg = max(0.7, np.sqrt(w * h) / STRIDE / 5)
            hm[c] = np.maximum(hm[c], np.exp(-((xx - iu) ** 2 + (yy - iv) ** 2) / (2 * sg ** 2)))
            reg[:, iv, iu], mask[iv, iu] = (u - iu, v - iv, np.log(max(w, 1) / 8), np.log(max(h, 1) / 8)), 1
            gt[k] = (c, cx, cy, w, h)
        return {"x": x, "present": torch.from_numpy(present), "bad": torch.from_numpy(bad), "hm": torch.from_numpy(hm),
                "reg": torch.from_numpy(reg), "mask": torch.from_numpy(mask), "gt": torch.from_numpy(gt), "i": i}
