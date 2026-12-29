"""python train.py --prep PREP --weights WEIGHTS --kind full --seed 0 --out RUN [--max_minutes 70]"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import faults  # noqa: F401  (sets import paths)
from dataset import Pairs, load_maps
from evaluate import average_precision
from model import _det_loss, decode, gather
from net import RobustFusion

VAL_FAULTS = ("clean", "ir_noise", "ir_blur", "ir_black", "rgb_black", "rgb_shift")     # seen families only


def loss_fn(o, b, w_rgb=0.7, w_flow=0.3, w_rel=0.2):
    li, _ = _det_loss(o["ir"], b, "i_", 0.1, 1.0)
    lr, _ = _det_loss(o["rgb"], b, "r_", 0.1, 1.0)
    loss = li + w_rgb * lr
    parts = {"ir": li.item(), "rgb": lr.item()}
    if "rel" in o:
        l = F.binary_cross_entropy_with_logits(o["rel"].float(), b["q"])
        loss, parts["rel"] = loss + w_rel * l, l.item()
    if "flow" in o:
        B, _, H, W = o["flow"].shape
        ind = b["i_ind"]                                          # target cell on the stride-4 grid -> stride 16
        w4 = W * 4
        cell = (ind // w4 // 4) * W + (ind % w4) // 4
        d = F.smooth_l1_loss(gather(o["flow"].float(), cell), b["fl"], reduction="none").sum(1)
        l = (d * b["fl_ok"]).sum() / b["fl_ok"].sum().clamp(min=1)
        loss, parts["flow"] = loss + w_flow * l, l.item()
    return loss, parts


@torch.no_grad()
def validate(net, prep, rows, maps, dev, bs, workers):
    net.eval()
    res = {}
    for f in VAL_FAULTS:
        ds = Pairs(prep, rows, maps, fault=f)
        D, G = [], []
        head, key = ("rgb", "box_rgb") if f == "ir_black" else ("ir", "box_ir")
        for b in DataLoader(ds, bs, num_workers=workers):
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                o = net(b["x"].to(dev), b["x2"].to(dev), b["stats"].to(dev).float())
            D += list(decode(o[head]).cpu().numpy())
            G += [None if np.isnan(g).any() else g for g in b[key].numpy()]
        res[f] = average_precision(D, G, 0.5)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--kind", default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_minutes", type=float, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--n_val", type=int, default=400)
    ap.add_argument("--train_split", default="train")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    rows = json.load(open(f"{a.prep}/index.json"))
    maps, _ = load_maps(f"{a.prep}/align_label.json")
    tr, va = [r for r in rows if r["split"] == a.train_split], [r for r in rows if r["split"] == "val"]
    va = va[:: max(1, len(va) // a.n_val)]
    dl = DataLoader(Pairs(a.prep, tr, maps, train=True), a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=amp, persistent_workers=a.workers > 0)
    net = RobustFusion(a.kind)
    net.warm_start(torch.load(f"{a.weights}/mid_aux.pt", map_location="cpu", weights_only=True)["model"])
    net.to(dev)
    new = [p for n, p in net.named_parameters() if n.startswith(("rel", "align"))]
    old = [p for n, p in net.named_parameters() if not n.startswith(("rel", "align"))]
    groups = [{"params": old, "lr": a.lr}] + ([{"params": new, "lr": 5 * a.lr}] if new else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    per = a.max_steps or len(dl)
    # the schedule follows elapsed time when there is a budget, so every run finishes its cosine decay
    t0, step, best, log = time.time(), 0, -1.0, []
    scaler = torch.amp.GradScaler(enabled=amp)
    base = [g["lr"] for g in opt.param_groups]
    print(a.kind, "seed", a.seed, "train", len(tr), "val", len(va), dev, flush=True)
    done = False
    for ep in range(a.epochs):
        net.train()
        tot, n = 0.0, 0
        for it, b in enumerate(dl):
            if it >= per:
                break
            prog = step / (per * a.epochs)
            if a.max_minutes:
                prog = max(prog, (time.time() - t0) / 60 / a.max_minutes)
            if prog >= 1:
                done = True
                break
            k = min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * prog))
            for g, l0 in zip(opt.param_groups, base):
                g["lr"] = l0 * k
            b = {x: v.to(dev, non_blocking=True) for x, v in b.items()}
            with torch.autocast(dev.type, enabled=amp):
                o = net(b["x"], b["x2"], b["stats"])
            loss, parts = loss_fn(o, b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            step, tot, n = step + 1, tot + loss.item(), n + 1
            if it % 200 == 0:
                print(f"  ep{ep} it{it} loss {loss.item():.3f}", {x: round(v, 3) for x, v in parts.items()}, flush=True)
        v = validate(net, a.prep, va, maps, dev, a.bs, a.workers)
        m = float(np.mean(list(v.values())))
        log.append({"epoch": ep, "step": step, "loss": tot / max(n, 1), "val": v, "val_mean": m, "min": (time.time() - t0) / 60})
        print(f"epoch {ep} loss {tot / max(n, 1):.3f} val {m:.4f}", {x: round(y, 3) for x, y in v.items()},
              f"{(time.time() - t0) / 60:.0f} min", flush=True)
        if m > best:
            best = m
            torch.save({"model": net.state_dict(), "kind": a.kind, "seed": a.seed, "epoch": ep, "val": v}, f"{a.out}/best.pt")
        json.dump({"args": vars(a), "log": log}, open(f"{a.out}/log.json", "w"), indent=1)
        if done:
            break


if __name__ == "__main__":
    main()
