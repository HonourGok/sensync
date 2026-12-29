"""Controlled sensor faults on raw frames (IR 640x512 gray, RGB 960x540 BGR), deterministic per frame.

Each fault touches one sensor. `stale` returns an earlier frame (sensor frozen); all others transform the current one.
"""
import cv2
import numpy as np

FAULTS = {                       # name -> sensor
    "clean": None,
    "ir_black": "ir", "ir_noise": "ir", "ir_blur": "ir", "ir_freeze": "ir",
    "rgb_black": "rgb", "rgb_fog": "rgb", "rgb_freeze": "rgb", "rgb_shift": "rgb",
    # never used for fitting, only for testing
    "ir_noise_mild": "ir", "ir_blur_mild": "ir", "ir_lowcontrast": "ir", "rgb_blur": "rgb",
}
SHIFT_ANGLE, SHIFT_PX = 2.0, (45.0, -30.0)      # RGB camera knocked: rotation (deg) + translation (RGB 960x540 px)


def shift_matrix(w, h):
    A = cv2.getRotationMatrix2D((w / 2, h / 2), SHIFT_ANGLE, 1.0)
    A[:, 2] += SHIFT_PX
    return A


def apply(name, ir, rgb, seed):
    """Everything except the freeze faults, which the caller implements by loading the frozen frame."""
    rng = np.random.default_rng(seed)
    if name == "ir_black":
        ir = np.clip(rng.normal(4, 2, ir.shape), 0, 255).astype(np.uint8)
    elif name == "ir_noise":
        ir = np.clip(ir.astype(np.float32) + rng.normal(0, 45, ir.shape), 0, 255).astype(np.uint8)
    elif name == "ir_blur":
        ir = cv2.GaussianBlur(ir, (0, 0), 7)
    elif name == "ir_noise_mild":
        ir = np.clip(ir.astype(np.float32) + rng.normal(0, 18, ir.shape), 0, 255).astype(np.uint8)
    elif name == "ir_blur_mild":
        ir = cv2.GaussianBlur(ir, (0, 0), 3)
    elif name == "ir_lowcontrast":                 # thermal crossover-like: scene and target at almost one temperature
        ir = np.clip((ir.astype(np.float32) - ir.mean()) * 0.08 + ir.mean() + rng.normal(0, 2, ir.shape), 0, 255).astype(np.uint8)
    elif name == "rgb_blur":
        rgb = cv2.GaussianBlur(rgb, (0, 0), 8)
    elif name == "rgb_black":
        rgb = np.clip(rng.normal(4, 2, rgb.shape), 0, 255).astype(np.uint8)
    elif name == "rgb_fog":
        rgb = np.clip(0.12 * cv2.GaussianBlur(rgb, (0, 0), 4).astype(np.float32) + 0.88 * 200
                      + rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
    elif name == "rgb_shift":
        h, w = rgb.shape[:2]
        rgb = cv2.warpAffine(rgb, shift_matrix(w, h), (w, h), borderMode=cv2.BORDER_REPLICATE)
    return ir, rgb
