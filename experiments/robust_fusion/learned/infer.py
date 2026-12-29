"""Run every method on one split under every fault; keep the best box of each detector.
python infer.py --prep PREP --weights W --selfcal align_selfcal.json --runs RUNS --split test --out DIR"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader

import faults  # noqa: F401  (sets import paths)
from dataset import Pairs, load_maps
from faults import TEST_SEEN, TEST_UNSEEN
from model import build, decode
from net import RobustFusion

FAULTS = ["clean"] + TEST_SEEN + TEST_UNSEEN


def main():
    ap = argparse.ArgumentParser()
    for k in ("prep", "weights", "selfcal", "runs", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--faults", default=",".join(FAULTS))
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [r for r in json.load(open(f"{a.prep}/index.json")) if r["split"] == a.split][:: a.every]
    maps, off = load_maps(a.selfcal if a.split == "test" else f"{a.prep}/align_label.json")
    if a.split != "test":
        off = {k: v[::3] for k, v in off.items()}                 # label file stores one offset per frame, loader expects 3
    nets = {}
    for m in ("ir", "rgb", "mid_aux"):
        c = torch.load(f"{a.weights}/{m}.pt", map_location="cpu", weights_only=True)
        n = build(c["mode"], False, False, c.get("aux", False))
        n.load_state_dict(c["model"])
        nets[m] = n.eval().to(dev)
    for p in sorted(glob.glob(f"{a.runs}/*/best.pt")):
        c = torch.load(p, map_location="cpu", weights_only=True)
        n = RobustFusion(c["kind"])
        n.load_state_dict(c["model"])
        nets[os.path.basename(os.path.dirname(p))] = n.eval().to(dev)
    for fault in a.faults.split(","):
        path = f"{a.out}/{a.split}_{fault}.pkl"
        if os.path.exists(path):
            continue
        out = []
        ds = Pairs(a.prep, rows, maps, fault=fault, offsets=off)
        for b in DataLoader(ds, a.bs, num_workers=a.workers):
            g = {k: b[k].to(dev).float() for k in ("x", "x2", "x2_off", "xn", "stats")}
            res = {}
            with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
                for n, m in nets.items():
                    if n in ("ir", "rgb", "mid_aux"):
                        o = m(g["xn"]) if n == "rgb" else (m(g["x"]) if n == "ir" else m(g["x"], g["x2_off"]))
                        res[n] = decode(o, 5).cpu().numpy()
                    else:
                        o = m(g["x"], g["x2"], g["stats"])
                        res[n] = (decode(o["ir"], 5).cpu().numpy(), decode(o["rgb"], 5).cpu().numpy(),
                                  torch.sigmoid(o["rel"]).float().cpu().numpy() if "rel" in o else None)
            for j, i in enumerate(b["idx"].tolist()):
                r = rows[i]
                o = off.get(r["seq"], [])
                o = np.nan_to_num(np.array(o[min(r["frame"] // 3, len(o) - 1)], float)) if len(o) else np.zeros(2)
                d = {n: (v[j] if not isinstance(v, tuple) else tuple(None if q is None else q[j] for q in v)) for n, v in res.items()}
                out.append({"seq": r["seq"], "frame": r["frame"], "ir_box": b["box_ir"][j].numpy(), "rgb_box": b["box_rgb"][j].numpy(),
                            "M": b["M"][j].numpy(), "raw": b["raw"][j].numpy(), "off": o, "det": d})
        pickle.dump(out, open(path, "wb"))
        print(a.split, fault, len(out), flush=True)


if __name__ == "__main__":
    main()
