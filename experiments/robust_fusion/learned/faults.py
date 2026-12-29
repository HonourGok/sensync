"""Training faults (random family and severity) and the fixed test faults, on raw images. See PROTOCOL.md."""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "antiuav_fusion")]
import corrupt  # noqa: E402

TEST_SEEN = ["ir_black", "ir_noise", "ir_blur", "ir_freeze", "rgb_black", "rgb_blur", "rgb_freeze", "rgb_shift"]
TEST_UNSEEN = ["ir_lowcontrast", "ir_stripe", "rgb_fog", "rgb_motion"]
FAMILIES = ("black", "noise", "blur", "freeze", "exposure", "blocks")


def u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def test_fault(name, ir, rgb, seed):
    """Freeze is handled by the loader. rgb_shift is applied through the returned images as in corrupt.py."""
    rng = np.random.default_rng(seed)
    if name == "ir_stripe":                                    # fixed-pattern column noise of an uncorrected thermal core
        return u8(ir + np.random.default_rng(7).normal(0, 28, (1, ir.shape[1])) + rng.normal(0, 4, ir.shape)), rgb
    if name == "rgb_motion":
        k = np.zeros((31, 31), np.float32)
        cv2.line(k, (0, 22), (30, 8), 1.0)
        return ir, cv2.filter2D(rgb, -1, k / k.sum())
    return corrupt.apply(name, ir, rgb, seed)


def train_fault(im, fam, s, rng):
    """One image, severity s in (0,1]. Returns (image, usable quality in [0,1])."""
    f = im.astype(np.float32)
    if fam == "black":
        return u8(rng.normal(rng.uniform(0, 12), rng.uniform(0.5, 3), im.shape)), 0.0
    if fam == "noise":
        return u8(f + rng.normal(0, 8 + 55 * s, im.shape)), 1 - 0.7 * s
    if fam == "blur":
        return cv2.GaussianBlur(im, (0, 0), 1 + 9 * s), 1 - 0.8 * s
    if fam == "exposure":
        g = 1 - 0.75 * s if rng.random() < 0.5 else 1 + 2.5 * s
        return u8(f * g), 1 - 0.5 * s
    if fam == "blocks":
        out, h, w = im.copy(), *im.shape[:2]
        for _ in range(int(2 + 10 * s)):
            bh, bw = int(rng.uniform(0.05, 0.25) * h), int(rng.uniform(0.05, 0.3) * w)
            y, x = rng.integers(0, h - bh), rng.integers(0, w - bw)
            out[y:y + bh, x:x + bw] = rng.integers(0, 255)
        return out, 1 - 0.6 * s
    raise ValueError(fam)


def knock(rng, w, h, big):
    """Random RGB camera displacement in native RGB pixels (3x3)."""
    a = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-3, 3) if big else 0.0, 1.0)
    r, t = (rng.uniform(15, 70) if big else 14 * np.sqrt(rng.uniform())), rng.uniform(0, 2 * np.pi)
    a[:, 2] += r * np.cos(t), r * np.sin(t)
    return np.vstack([a, [0, 0, 1]])
