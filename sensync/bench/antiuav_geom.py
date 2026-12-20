"""Anti-UAV RGB-T: validate RGB -> IR image-plane alignment (sensync.align.image_map) on real data.

Every sequence has independent RGB (1920x1080) and IR (640x512) box labels at the same frame index, so the labels
give ground-truth correspondences. All fits are scored on data they were NOT fitted to:
  naive            : plain resize 1920x1080 -> 640x512
  rec_static       : map fitted on the OTHER sequences of the same recording (kind chosen by blocked CV)
  rec+causal / rec+centered : rec_static + OffsetTracker on this sequence's residuals (W=5 frames)
  selfcal_*        : NO labels from the RGB-IR pairing are used to fit: each camera gets simulated detections
                     derived from its own labels (20 % misses, 2 px jitter, 15 % clutter in IR); the map is
                     self-calibrated on this sequence only and scored against the labels.
  oracle_centre    : transferred box placed exactly on the IR centre (only size from the map) -> IoU ceiling set by
                     the different box-drawing conventions of the two label sets.
Usage: python bench/antiuav_geom.py DATA_ROOT OUT.json
"""
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sensync.align.image_map import (ImageMap, OffsetTracker, fit_image_map, select_image_map,  # noqa: E402
                                     self_calibrate, transfer_metrics)


def boxes(J):
    b = np.array([r if len(r) == 4 else [np.nan] * 4 for r in J["gt_rect"]], float)
    b[np.array(J["exist"]) == 0] = np.nan
    b[(b[:, 2] <= 0) | (b[:, 3] <= 0)] = np.nan
    return b


def ctr(b):
    return b[:, :2] + b[:, 2:] / 2


def sim_dets(b, rng, p_miss=0.2, jitter=2.0, p_clutter=0.0, W=640, H=512):
    out = []
    for r in b:
        d = []
        if np.isfinite(r).all() and rng.random() > p_miss:
            d.append([r[0] + rng.normal(0, jitter), r[1] + rng.normal(0, jitter), r[2], r[3], 0.9])
        if rng.random() < p_clutter:
            d.append([rng.uniform(0, W), rng.uniform(0, H), 20, 20, 0.95])
        out.append(np.array(d).reshape(-1, 5))
    return out


def main(root, out_path):
    seqs = []
    for split in ("train", "val", "test"):
        for d in sorted(glob.glob(f"{root}/{split}/*")):
            bi = boxes(json.load(open(f"{d}/infrared.json")))
            bv = boxes(json.load(open(f"{d}/visible.json")))
            seqs.append((split, os.path.basename(d), bi, bv))
    byrec = collections.defaultdict(list)
    for s in seqs:
        byrec[s[1][:15]].append(s)
    naive = ImageMap("affine", np.array([[640 / 1920, 0, 0], [0, 512 / 1080, 0], [0, 0, 1.0]]))
    rows = []
    rng = np.random.default_rng(0)
    for split, name, bi, bv in seqs:
        ok = np.isfinite(bi).all(1) & np.isfinite(bv).all(1)
        if ok.sum() < 50:
            continue
        row = {"split": split, "seq": name, "n": int(ok.sum()), "naive": transfer_metrics(naive, bv, bi)}
        others = [s for s in byrec[name[:15]] if s[1] != name]
        if others:
            S = np.concatenate([ctr(o[3]) for o in others])
            D = np.concatenate([ctr(o[2]) for o in others])
            m, rep = select_image_map(S, D, frames=np.arange(len(S)))
            row["rec_kind"] = rep["chosen"]
            row["rec_static"] = transfer_metrics(m, bv, bi)
            r = ctr(bi) - m.apply(np.nan_to_num(ctr(bv)))
            r[~ok] = np.nan
            for mode in ("causal", "centered"):
                off, _, _ = OffsetTracker(window=5, mode=mode, gate_px=25).run(r)
                row[f"rec+{mode}"] = transfer_metrics(m, bv, bi, off)
            tb = m.apply_boxes(np.nan_to_num(bv))
            tb[:, :2] = ctr(np.nan_to_num(bi)) - tb[:, 2:] / 2
            row["oracle_centre"] = transfer_metrics(ImageMap("translation", np.eye(3)), tb, bi)
        # label-free self-calibration on this sequence only
        dv = sim_dets(bv, rng, W=1920, H=1080)
        di = sim_dets(bi, rng, p_clutter=0.15)
        res = self_calibrate(dv, di)
        row["selfcal_status"] = res.report["status"]
        if res.map is not None:
            row["selfcal_static"] = transfer_metrics(res.map, bv, bi)
            off, _, _ = OffsetTracker(window=5, mode="causal", gate_px=25).run(res.residuals())
            row["selfcal+causal"] = transfer_metrics(res.map, bv, bi, off)
        rows.append(row)
    keys = ["naive", "rec_static", "rec+causal", "rec+centered", "selfcal_static", "selfcal+causal", "oracle_centre"]
    summary = {}
    for split in ("all", "test"):
        R = [r for r in rows if split == "all" or r["split"] == split]
        summary[split] = {}
        for k in keys:
            v = [r[k] for r in R if k in r and r[k].get("n")]
            if not v:
                continue
            summary[split][k] = {
                "n_seq": len(v),
                "center_err_median_px": float(np.median([x["center_err_median_px"] for x in v])),
                "center_err_p90_px": float(np.median([x["center_err_p90_px"] for x in v])),
                "iou_ge_0.5": float(np.mean([x["iou_ge_0.5"] for x in v])),
            }
        summary[split]["selfcal_status"] = dict(collections.Counter(r["selfcal_status"] for r in R))
        summary[split]["rec_kind"] = dict(collections.Counter(r.get("rec_kind") for r in R))
    json.dump({"summary": summary, "per_sequence": rows}, open(out_path, "w"), indent=1)
    for split, s in summary.items():
        print(f"== {split}")
        for k in keys:
            if k in s:
                x = s[k]
                print(f"  {k:15s} n={x['n_seq']:3d}  centre err median {x['center_err_median_px']:6.2f} px "
                      f"(p90 {x['center_err_p90_px']:6.1f})  IoU>=0.5 {x['iou_ge_0.5']:.3f}")
        print("  self-cal status", s["selfcal_status"], "| chosen kinds", s["rec_kind"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
