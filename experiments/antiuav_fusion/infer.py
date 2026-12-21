"""Test pipeline (official test split, recordings never seen in training). Alignment at test time uses NO labels.

1. IR model and native-RGB model -> detections in their own images
2. sensync self-calibration per test sequence from those detections (+ causal offset tracking) -> align_selfcal.json;
   its accuracy is scored against the RGB/IR labels (the labels are used only for scoring)
3. rgbw / early / mid models on RGB warped with the label-free alignment; also with the label-based oracle alignment
4. late fusion of IR + RGB detections
5. robustness: early / mid with extra RGB shifts of 5, 10, 20 px
-> results.json, results.md
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Alignment, FrameSet  # noqa: E402
from evaluate import summarize  # noqa: E402
from model import build  # noqa: E402
from prepare import _sensync  # noqa: E402
from train import predict  # noqa: E402


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = build(ck["mode"], pretrained=False, temporal=ck.get("temporal", False), aux=ck.get("aux", False)).to(dev)
    m.load_state_dict(ck["model"])
    m.flags = {"temporal": ck.get("temporal", False)}
    return m


def run(model, data, rows, mode, align, dev, bs, workers, shift=None):
    ds = FrameSet(data, rows, mode, align, extra_shift=shift, temporal=getattr(model, "flags", {}).get("temporal", False))
    dl = DataLoader(ds, bs, num_workers=workers)
    d = predict(model, dl, dev, dev.type == "cuda")
    return [d[i] for i in range(len(rows))]


def map_boxes(M, b):
    """Boxes (k,5) through a 3x3 map (+ offset already inside M)."""
    b = np.asarray(b, float).reshape(-1, 5)
    if not len(b):
        return b
    c = b[:, :2] + b[:, 2:4] / 2
    q = np.column_stack([c, np.ones(len(c))]) @ M.T
    cm = q[:, :2] / q[:, 2:3]
    s = np.sqrt(abs(np.linalg.det(M[:2, :2])))
    wh = b[:, 2:4] * s
    return np.column_stack([cm - wh / 2, wh, b[:, 4]])


def late_fuse(a, b, k=10):
    """Noisy-OR fusion of two detection lists already in the same image (IR grid)."""
    a, b = np.asarray(a).reshape(-1, 5), np.asarray(b).reshape(-1, 5)
    used, out = np.zeros(len(b), bool), []
    for d in a[np.argsort(-a[:, 4])]:
        best, bj = None, -1
        for j, e in enumerate(b):
            if used[j]:
                continue
            dist = np.linalg.norm((d[:2] + d[2:4] / 2) - (e[:2] + e[2:4] / 2))
            gate = max(8.0, 0.5 * max(d[2], d[3], e[2], e[3]))
            if dist < gate and (best is None or dist < best):
                best, bj = dist, j
        if bj >= 0:
            used[bj] = True
            e = b[bj]
            w = np.array([d[4], e[4]]) / (d[4] + e[4] + 1e-9)
            box = w[0] * d[:4] + w[1] * e[:4]
            out.append([*box, 1 - (1 - d[4]) * (1 - e[4])])
        else:
            out.append(list(d))
    out += [list(e) for j, e in enumerate(b) if not used[j]]
    out = np.array(out).reshape(-1, 5)
    return out[np.argsort(-out[:, 4])][:k]


def selfcal(rows, dets_rgb, dets_ir, stride, prior, min_score=0.3):
    """prior: 3x3 fallback map (median of TRAIN-recording label maps; uses no test labels)."""
    OffsetTracker, _ = _sensync()
    from sensync.align.image_map import self_calibrate, transfer_metrics
    byseq = collections.defaultdict(list)
    for i, r in enumerate(rows):
        byseq[r["seq"]].append(i)
    maps, offsets, reps, metr = {}, {}, {}, {}
    for seq, idx in byseq.items():
        idx = sorted(idx, key=lambda i: rows[i]["frame"])
        res = self_calibrate([dets_rgb[i] for i in idx], [dets_ir[i] for i in idx], min_score=min_score,
                             thresh_px=8.0, assoc_gate_px=25.0)
        reps[seq] = res.report
        if res.map is None:
            continue
        off, _, _ = OffsetTracker(window=5, mode="causal", gate_px=25).run(res.residuals())
        maps[seq] = {"kind": res.map.kind, "matrix": res.map.params.tolist()}
        offsets[seq] = np.round(off, 2).tolist()
        rb = np.array([rows[i]["rgb_box"] or [np.nan] * 4 for i in idx], float)
        ib = np.array([rows[i]["ir_box"] or [np.nan] * 4 for i in idx], float)
        metr[seq] = {"static": transfer_metrics(res.map, rb, ib), "causal": transfer_metrics(res.map, rb, ib, off)}
    # fallback for refused sequences: pool the recording's other sequences' maps (median matrix)
    for seq in byseq:
        if seq not in maps:
            same = [np.array(maps[s]["matrix"]) for s in maps if s[:15] == seq[:15]]
            if same:
                maps[seq] = {"kind": "fallback_recording", "matrix": np.median(same, 0).tolist()}
            else:
                maps[seq] = {"kind": "fallback_train_prior", "matrix": np.asarray(prior).tolist()}
            offsets[seq] = []
    agg = {}
    for k in ("static", "causal"):
        v = [m[k] for m in metr.values() if m[k].get("n")]
        if not v:
            agg[k] = {"n_seq": 0}
            continue
        agg[k] = {"n_seq": len(v),
                  "center_err_median_px": float(np.median([x["center_err_median_px"] for x in v])),
                  "iou_ge_0.5": float(np.mean([x["iou_ge_0.5"] for x in v]))}
    agg["status"] = dict(collections.Counter(r["status"] for r in reps.values()))
    return ({"maps": maps, "offsets": offsets, "offset_frame_stride": {s: stride for s in byseq}},
            {"summary": agg, "per_sequence": metr, "reports": reps})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stride_test", type=int, default=3)
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--test_every", type=int, default=1, help="smoke test: keep every n-th test frame")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [r for r in json.load(open(f"{a.data}/index.json")) if r["split"] == "test"]
    if a.max_test:
        keep = sorted({r["seq"] for r in rows})[: a.max_test]
        rows = [r for r in rows if r["seq"] in keep]
    rows = rows[:: a.test_every]
    gt_ir = [None if r["ir_box"] is None else np.array(r["ir_box"]) for r in rows]
    gt_rgb = [None if r["rgb_box"] is None else np.array(r["rgb_box"]) for r in rows]
    oracle = Alignment(json.load(open(f"{a.data}/align_label.json")))
    R = {}
    dets = {}
    have = {m: os.path.exists(f"{a.runs}/{m}/best.pt") for m in ("ir", "rgb", "rgbw", "early", "mid")}
    print("models found", have, flush=True)
    for m in ("ir", "rgb"):
        if have[m]:
            dets[m] = run(load_model(f"{a.runs}/{m}/best.pt", dev), a.data, rows, m, None, dev, a.bs, a.workers)
            R[f"{m}_only"] = summarize(dets[m], gt_rgb if m == "rgb" else gt_ir, rows)
            print(m, "AP50", R[f"{m}_only"]["AP50"], flush=True)
    if not (have["ir"] and have["rgb"]):
        json.dump(R, open(f"{a.out}/results.json", "w"), indent=1)
        return
    # ---- label-free alignment
    lab = json.load(open(f"{a.data}/align_label.json"))
    prior = np.median([np.array(v["matrix"]) for v in lab["maps"].values() if v["split"] == "train"], 0)
    al, al_rep = selfcal(rows, dets["rgb"], dets["ir"], a.stride_test, prior)
    json.dump(al, open(f"{a.out}/align_selfcal.json", "w"))
    json.dump(al_rep, open(f"{a.out}/align_selfcal_report.json", "w"), indent=1)
    R["alignment_label_free"] = al_rep["summary"]
    print("alignment", al_rep["summary"], flush=True)
    selfal = Alignment(al)
    # ---- RGB detections mapped to IR grid, and late fusion
    mapped = [map_boxes(selfal.matrix(r["seq"], r["frame"]), d) for r, d in zip(rows, dets["rgb"])]
    R["rgb_only_mapped_to_ir"] = summarize(mapped, gt_ir, rows)
    R["late_fusion"] = summarize([late_fuse(x, y) for x, y in zip(dets["ir"], mapped)], gt_ir, rows)
    print("late AP50", R["late_fusion"]["AP50"], flush=True)
    # ---- RGB-on-IR-grid models
    rng = np.random.default_rng(0)
    for m in ("rgbw", "early", "mid"):
        if not have[m]:
            continue
        net = load_model(f"{a.runs}/{m}/best.pt", dev)
        R[f"{m}_selfcal"] = summarize(run(net, a.data, rows, m, selfal, dev, a.bs, a.workers), gt_ir, rows)
        R[f"{m}_oracle"] = summarize(run(net, a.data, rows, m, oracle, dev, a.bs, a.workers), gt_ir, rows)
        print(m, "AP50 selfcal", R[f"{m}_selfcal"]["AP50"], "oracle", R[f"{m}_oracle"]["AP50"], flush=True)
        if m in ("early", "mid"):
            sub = list(range(0, len(rows), 3))           # robustness on every 3rd test frame
            srows = [rows[i] for i in sub]
            sgt = [gt_ir[i] for i in sub]
            base = run(net, a.data, srows, m, selfal, dev, a.bs, a.workers)
            R[f"{m}_selfcal_shift0_subset"] = summarize(base, sgt)
            for px in (5, 10, 20):
                ang = rng.uniform(0, 2 * np.pi, len(srows))
                sh = px * np.column_stack([np.cos(ang), np.sin(ang)])
                R[f"{m}_selfcal_shift{px}_subset"] = summarize(
                    run(net, a.data, srows, m, selfal, dev, a.bs, a.workers, shift=sh), sgt)
                print(m, "shift", px, R[f"{m}_selfcal_shift{px}_subset"]["AP50"], flush=True)
        json.dump(R, open(f"{a.out}/results.json", "w"), indent=1)
    json.dump(R, open(f"{a.out}/results.json", "w"), indent=1)
    write_md(R, f"{a.out}/results.md")


def write_md(R, path):
    L = ["| Model | AP50 | AP25 | recall@top1 | false alarm (empty) | day AP50 | night AP50 | TC AP50 | LI AP50 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, v in R.items():
        if "AP50" not in v:
            continue
        s = v.get("subsets", {})
        g = lambda n: f"{s[n]['AP50']:.3f}" if n in s and s[n]['AP50'] == s[n]['AP50'] else "-"  # noqa: E731
        L.append(f"| {k} | {v['AP50']:.3f} | {v['AP25']:.3f} | {v['recall_top1']:.3f} | {v['false_alarm_empty']:.3f}"
                 f" | {g('day')} | {g('night')} | {g('TC')} | {g('LI')} |")
    if "alignment_label_free" in R:
        L += ["", "Label-free alignment (test): " + json.dumps(R["alignment_label_free"])]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
