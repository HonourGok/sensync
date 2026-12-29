"""Cache, for every fault, the outputs of the three detectors and simple image statistics of both sensors.

Experts: ir (IR only), rgb (native RGB image only), mid_aux (mid fusion, RGB warped by the CURRENT calibration).
The calibration is not told about the fault, as in the field. Exported OpenVINO models (see export_ov.py).
Usage: python run_experts.py --prep PREP --weights W --out CACHE [--every 6] [--faults clean,ir_black]
"""
import argparse
import json
import os
import pickle
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "antiuav_fusion")]
from common import IR_H, IR_W  # noqa: E402
from corrupt import FAULTS, apply  # noqa: E402
from data import Alignment, _norm  # noqa: E402
from model import decode  # noqa: E402

FREEZE_AT = 0.25        # sensor freezes after this fraction of the sequence
STRIDE = 3              # kept-frame stride of prepare.py


class Experts:
    def __init__(self, weights, names=("ir", "rgb", "mid_aux")):
        import openvino as ov                       # only the CPU demo path needs it
        core = ov.Core()
        self.m = {n: core.compile_model(f"{weights}/{n}.xml", "CPU", {"PERFORMANCE_HINT": "LATENCY"}) for n in names}

    def _run(self, n, *x):
        r = self.m[n]([v[None] for v in x])
        return decode({k: torch.from_numpy(np.array(r[i])) for i, k in enumerate(("hm", "wh", "reg"))}, 3)[0].numpy()

    def ir(self, ir):
        return self._run("ir", _norm(cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)))

    def rgb(self, rgb):
        im = cv2.copyMakeBorder(rgb, 0, 4, 0, 0, cv2.BORDER_CONSTANT, value=0)
        return self._run("rgb", _norm(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))

    def fused(self, ir, rgb, M, name="mid_aux"):
        w = cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), M, (IR_W, IR_H), flags=cv2.INTER_LINEAR)
        return self._run(name, _norm(cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB)), _norm(w))


def image_stats(im, prev):
    """mean, std, log sharpness, log noise level, mean change against the previous frame."""
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    p = prev if prev.ndim == 2 else cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    f = g.astype(np.float32)
    lap = cv2.Laplacian(f, cv2.CV_32F)
    noise = np.median(np.abs(f - cv2.medianBlur(g, 3))) * 1.4826 + np.mean(np.abs(f - cv2.medianBlur(g, 3))) * 0.1
    return [float(f.mean()), float(f.std()), float(np.log1p(lap.var())), float(np.log1p(noise)),
            float(np.log1p(cv2.absdiff(g, p).mean() * 10))]


def load(prep, seq, f):
    p = f"{prep}/frames/{seq}/{f:04d}"
    return cv2.imread(p + "_ir.jpg", 0), cv2.imread(p + "_rgb.jpg")


def observe(prep, seq, f, fault, n_frames, seed):
    """What the two sensors deliver at frame f under a fault."""
    ir, rgb = load(prep, seq, f)
    if fault.endswith("freeze"):
        k = int(n_frames * FREEZE_AT)
        if f > k * STRIDE:
            fi, fr = load(prep, seq, k * STRIDE)
            ir, rgb = (fi, rgb) if fault[:2] == "ir" else (ir, fr)
        return ir, rgb
    return apply(fault, ir, rgb, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--faults", default=",".join(FAULTS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = json.load(open(f"{a.prep}/index.json"))
    n = {}
    for r in rows:
        n[r["seq"]] = max(n.get(r["seq"], 0), r["frame"] // STRIDE + 1)
    rows = [r for r in rows if (r["frame"] // STRIDE) % a.every == 0]
    # test: label-free self-calibration of the submitted pipeline; val (training recordings): label-based map
    al = {"test": Alignment(json.load(open(f"{a.weights}/align_selfcal.json"))),
          "val": Alignment(json.load(open(f"{a.prep}/align_label.json")))}
    ex = Experts(a.weights)
    clean = None
    if os.path.exists(f"{a.out}/clean.pkl"):
        clean = pickle.load(open(f"{a.out}/clean.pkl", "rb"))
    for fault in a.faults.split(","):
        out = []
        for i, r in enumerate(rows):
            f, seq = r["frame"], r["seq"]
            ir, rgb = observe(a.prep, seq, f, fault, n[seq], 2 * i)
            pi, pr = observe(a.prep, seq, max(f - STRIDE, 0) if f else STRIDE, fault, n[seq], 2 * i + 1)
            M = al[r["split"]].matrix(seq, f)
            same = clean is not None and len(clean) == len(rows)       # untouched sensor: reuse
            d_ir = clean[i]["ir"] if same and FAULTS[fault] == "rgb" else ex.ir(ir)
            d_rgb = clean[i]["rgb"] if same and FAULTS[fault] == "ir" else ex.rgb(rgb)
            out.append({"row": r, "M": M, "ir": d_ir, "rgb": d_rgb, "mid_aux": ex.fused(ir, rgb, M),
                        "s_ir": image_stats(ir, pi), "s_rgb": image_stats(rgb, pr)})
        pickle.dump(out, open(f"{a.out}/{fault}.pkl", "wb"))
        clean = out if fault == "clean" else clean
        print(fault, len(out), flush=True)


if __name__ == "__main__":
    main()
