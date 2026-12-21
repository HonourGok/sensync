"""Extract frames and compute RGB -> IR alignment from labels.

Outputs (in --out):
  frames/<seq>/<frame>_ir.jpg (640x512), <frame>_rgb.jpg (960x540)
  index.json   : one row per kept frame: split, seq, frame, ir_box, rgb_box (960x540 px), night, attrs
  align_label.json : per recording, label-based map (RGB 960x540 px -> IR px) and per-frame centred offsets.
      train/val: used to build the training inputs.
      test     : ORACLE ONLY (reported for comparison); test-time fusion uses the label-free alignment of infer.py.
"""
import argparse
import collections
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RGB_H, RGB_SCALE, RGB_W, attributes, boxes, ctr, is_night, list_sequences  # noqa: E402


def _sensync():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "..", "..", "sensync"), os.environ.get("SENSYNC_PATH", "")):
        if p and os.path.isdir(os.path.join(p, "sensync")):
            sys.path.insert(0, p)
    from sensync.align.image_map import OffsetTracker, select_image_map
    return OffsetTracker, select_image_map


def extract(job):
    d, seq, idx, out = job
    os.makedirs(f"{out}/frames/{seq}", exist_ok=True)
    want = set(idx)
    for mod in ("infrared", "visible"):
        cap = cv2.VideoCapture(f"{d}/{mod}.mp4")
        i = 0
        while True:
            ok, f = cap.read()
            if not ok or i > max(idx):
                break
            if i in want:
                if mod == "visible":
                    f = cv2.resize(f, (RGB_W, RGB_H), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(f"{out}/frames/{seq}/{i:04d}_rgb.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])
                else:
                    cv2.imwrite(f"{out}/frames/{seq}/{i:04d}_ir.jpg", cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
            i += 1
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride_train", type=int, default=10)
    ap.add_argument("--stride_val", type=int, default=5)
    ap.add_argument("--stride_test", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: N sequences per split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temporal", action="store_true", help="also extract frame i-1 for every kept frame")
    a = ap.parse_args()
    OffsetTracker, select_image_map = _sensync()
    os.makedirs(a.out, exist_ok=True)
    seqs = list_sequences(a.root)
    if a.limit:
        keep = []
        for sp in ("train", "val", "test"):
            keep += [s for s in seqs if s[0] == sp][: a.limit]
        seqs = keep
    attrs = attributes(a.root)
    lab = {}
    for split, seq, d in seqs:
        bi = boxes(json.load(open(f"{d}/infrared.json")))
        bv = boxes(json.load(open(f"{d}/visible.json"))) * RGB_SCALE
        lab[seq] = (split, d, bi, bv)

    # ---- label-based alignment, per recording (RGB 960x540 px -> IR px)
    byrec = collections.defaultdict(list)
    for seq in lab:
        byrec[seq[:15]].append(seq)
    align = {"maps": {}, "offsets": {}, "reports": {}}
    for rec, ss in byrec.items():
        S = np.concatenate([ctr(lab[s][3]) for s in ss])
        D = np.concatenate([ctr(lab[s][2]) for s in ss])
        m, rep = select_image_map(S, D, kinds=("similarity", "affine", "homography"))
        align["maps"][rec] = {"kind": m.kind, "matrix": m.params.tolist(), "split": lab[ss[0]][0]}
        align["reports"][rec] = rep
        for s in ss:
            r = ctr(lab[s][2]) - m.apply(np.nan_to_num(ctr(lab[s][3])))
            r[~(np.isfinite(lab[s][2]).all(1) & np.isfinite(lab[s][3]).all(1))] = np.nan
            off, _, _ = OffsetTracker(window=5, mode="centered", gate_px=25).run(r)
            align["offsets"][s] = np.round(off, 2).tolist()
    json.dump(align, open(f"{a.out}/align_label.json", "w"))

    # ---- frames
    stride = {"train": a.stride_train, "val": a.stride_val, "test": a.stride_test}
    rows, jobs = [], []
    for seq, (split, d, bi, bv) in lab.items():
        idx = list(range(0, len(bi), stride[split]))
        ext = sorted(set(idx) | ({max(i - 1, 0) for i in idx} if a.temporal else set()))
        jobs.append((d, seq, ext, a.out))
        for i in idx:
            rows.append({"split": split, "seq": seq, "frame": i,
                         "ir_box": None if not np.isfinite(bi[i]).all() else bi[i].round(2).tolist(),
                         "rgb_box": None if not np.isfinite(bv[i]).all() else bv[i].round(2).tolist(),
                         "night": is_night(seq), "attrs": attrs[seq]})
    with Pool(a.workers) as p:
        for k, s in enumerate(p.imap_unordered(extract, jobs)):
            if k % 25 == 0:
                print(f"frames {k}/{len(jobs)}", flush=True)
    json.dump(rows, open(f"{a.out}/index.json", "w"))
    c = collections.Counter(r["split"] for r in rows)
    print("frames per split", dict(c), "| maps", collections.Counter(v["kind"] for v in align["maps"].values()))


if __name__ == "__main__":
    main()
