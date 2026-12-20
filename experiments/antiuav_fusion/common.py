"""Shared paths, label loading and splits for the Anti-UAV RGB-T fusion experiment."""
import collections
import glob
import json
import os

import numpy as np

IR_W, IR_H = 640, 512          # IR frames, also the grid every fused model works on
RGB_W, RGB_H = 960, 540        # RGB frames are stored at half of 1920x1080
RGB_SCALE = 0.5
# Validation = whole held-out recordings (the official val shares recordings with train). Chosen to mix day/dusk.
VAL_RECORDINGS = ["20190925_131530", "20190926_141816", "20190925_193610", "20190926_102042", "20190926_183941"]


def boxes(J):
    b = np.array([r if len(r) == 4 else [np.nan] * 4 for r in J["gt_rect"]], float)
    b[np.array(J["exist"]) == 0] = np.nan
    b[(b[:, 2] <= 0) | (b[:, 3] <= 0)] = np.nan
    return b


def ctr(b):
    return b[:, :2] + b[:, 2:] / 2


def is_night(seq):
    return int(seq[9:11]) >= 18          # late September, China: dusk/dark from ~18:00


def list_sequences(root):
    """[(split, seq, dir)] with split in train / val (held-out recordings) / test (official test)."""
    out = []
    for official in ("train", "val", "test"):
        for d in sorted(glob.glob(f"{root}/{official}/*")):
            seq = os.path.basename(d)
            split = "test" if official == "test" else ("val" if seq[:15] in VAL_RECORDINGS else "train")
            out.append((split, seq, d))
    return out


def attributes(root):
    a = {}
    for f in glob.glob(f"{root}/label_new/*.json"):
        a.update(json.load(open(f)))
    return collections.defaultdict(list, a)
