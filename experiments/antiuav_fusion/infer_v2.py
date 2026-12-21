"""Round 2 test: models trained with RGB's own labels as auxiliary target and/or frame t-1, on the official test,
with the round-1 label-free alignment (align_selfcal.json from IR + RGB detectors; no test labels).
Also: per-scale RGB gate weights of the mid-fusion models (day vs night), and robustness to extra RGB shifts.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Alignment, FrameSet  # noqa: E402
from evaluate import summarize  # noqa: E402
from infer import load_model, run  # noqa: E402
from model import decode  # noqa: E402


@torch.no_grad()
def gates(model, data, rows, align, dev, bs, workers):
    """Mean RGB weight of the gated fusion at each scale, per frame."""
    ds = FrameSet(data, rows, "mid", align, temporal=model.flags["temporal"])
    dl = DataLoader(ds, bs, num_workers=workers)
    model.eval()
    out = np.zeros((len(rows), 4))
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            model(b["x"], b["x2"])
        g = np.stack([x[:, 1].float().mean((1, 2)).cpu().numpy() for x in model.last_gates], 1)
        out[b["idx"].cpu().numpy()] = g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--v1", required=True, help="round-1 results dir (align_selfcal.json, results.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="ir_t,mid_aux,mid_t,mid_aux_t")
    ap.add_argument("--robust", default="mid_aux_t,mid_aux")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--test_every", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [r for r in json.load(open(f"{a.data}/index.json")) if r["split"] == "test"]
    if a.max_test:
        keep = sorted({r["seq"] for r in rows})[: a.max_test]
        rows = [r for r in rows if r["seq"] in keep]
    rows = rows[:: a.test_every]
    gt = [None if r["ir_box"] is None else np.array(r["ir_box"]) for r in rows]
    selfal = Alignment(json.load(open(f"{a.v1}/align_selfcal.json")))
    oracle = Alignment(json.load(open(f"{a.data}/align_label.json")))
    R = {}
    v1 = f"{a.v1}/results.json"
    if os.path.exists(v1):
        R["v1"] = {k: {kk: v[kk] for kk in ("AP50", "AP25", "recall_top1", "false_alarm_empty", "subsets") if kk in v}
                   for k, v in json.load(open(v1)).items() if isinstance(v, dict) and "AP50" in v}
    rng = np.random.default_rng(0)
    for name in a.models.split(","):
        path = f"{a.runs}/{name}/best.pt"
        if not os.path.exists(path):
            print("missing", name, flush=True)
            continue
        net = load_model(path, dev)
        mode = torch.load(path, map_location="cpu", weights_only=False)["mode"]
        R[f"{name}"] = summarize(run(net, a.data, rows, mode, selfal, dev, a.bs, a.workers), gt, rows)
        print(name, "AP50 selfcal", round(R[name]["AP50"], 4), flush=True)
        if mode == "mid":
            R[f"{name}_oracle"] = summarize(run(net, a.data, rows, mode, oracle, dev, a.bs, a.workers), gt, rows)
            g = gates(net, a.data, rows, selfal, dev, a.bs, a.workers)
            night = np.array([r["night"] for r in rows])
            R[f"{name}_rgb_gate"] = {"all": g.mean(0).round(4).tolist(), "day": g[~night].mean(0).round(4).tolist(),
                                     "night": g[night].mean(0).round(4).tolist() if night.any() else None,
                                     "scales": "stride 4, 8, 16, 32"}
            print(name, "rgb gate", R[f"{name}_rgb_gate"], flush=True)
            if name in a.robust.split(","):
                sub = list(range(0, len(rows), 3))
                srows, sgt = [rows[i] for i in sub], [gt[i] for i in sub]
                R[f"{name}_shift0_subset"] = summarize(run(net, a.data, srows, mode, selfal, dev, a.bs, a.workers), sgt)
                for px in (5, 10, 20):
                    ang = rng.uniform(0, 2 * np.pi, len(srows))
                    sh = px * np.column_stack([np.cos(ang), np.sin(ang)])
                    R[f"{name}_shift{px}_subset"] = summarize(
                        run(net, a.data, srows, mode, selfal, dev, a.bs, a.workers, shift=sh), sgt)
                    print(name, "shift", px, round(R[f"{name}_shift{px}_subset"]["AP50"], 4), flush=True)
        json.dump(R, open(f"{a.out}/results_v2.json", "w"), indent=1)
    write_md(R, f"{a.out}/results_v2.md")


def write_md(R, path):
    L = ["| Model | AP50 | AP25 | recall@top1 | false alarm (empty) | day AP50 | night AP50 | TC AP50 |",
         "|---|---|---|---|---|---|---|---|"]

    def line(k, v):
        s = v.get("subsets", {})
        g = lambda n: f"{s[n]['AP50']:.3f}" if n in s else "-"  # noqa: E731
        return (f"| {k} | {v['AP50']:.3f} | {v['AP25']:.3f} | {v['recall_top1']:.3f} | {v['false_alarm_empty']:.3f} | "
                f"{g('day')} | {g('night')} | {g('TC')} |")
    for k in ("ir_only", "early_selfcal", "mid_selfcal", "mid_oracle"):
        if k in R.get("v1", {}):
            L.append(line("v1 " + k, R["v1"][k]))
    for k, v in R.items():
        if k != "v1" and isinstance(v, dict) and "AP50" in v:
            L.append(line(k, v))
    for k, v in R.items():
        if k.endswith("_rgb_gate"):
            L.append(f"\n{k}: {json.dumps(v)}")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
