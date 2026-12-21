"""Train one detector. Model selection on held-out recordings (split 'val') by AP@0.5.

python train.py --data WORK --mode ir|rgb|rgbw|early|mid --out WORK/runs/<mode>
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Alignment, FrameSet  # noqa: E402
from evaluate import average_precision  # noqa: E402
from model import build, decode, loss_fn  # noqa: E402


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def predict(model, loader, dev, amp, k=10):
    model.eval()
    out = {}
    for b in loader:
        b = to_dev(b, dev)
        with torch.autocast(dev.type, enabled=amp):
            o = model(b["x"], b.get("x2"))
        d = decode(o, k).cpu().numpy()
        for i, det in zip(b["idx"].cpu().numpy(), d):
            out[int(i)] = det
    return out


def evaluate_rows(rows, dets, mode):
    key = "rgb_box" if mode == "rgb" else "ir_box"
    return average_precision([dets[i] for i in range(len(rows))], [r[key] for r in rows], 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--misalign_px", type=float, default=6.0, help="random RGB shift during training (fusion)")
    ap.add_argument("--mod_drop", type=float, default=0.15, help="prob. of blanking one sensor (fusion)")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: steps per epoch")
    ap.add_argument("--max_val", type=int, default=0)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--temporal", action="store_true", help="stack frame t-1 (needs prepare --temporal)")
    ap.add_argument("--aux", action="store_true", help="mid only: auxiliary RGB head with RGB's own labels")
    ap.add_argument("--max_minutes", type=float, default=0, help="time budget: epochs are cut after epoch 0 to fit")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    rows = json.load(open(f"{a.data}/index.json"))
    align = Alignment(json.load(open(f"{a.data}/align_label.json")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    if a.max_val:
        va = va[:: max(1, len(va) // a.max_val)][: a.max_val]
    fusion = a.mode in ("early", "mid")
    ds_tr = FrameSet(a.data, tr, a.mode, align, train=True, misalign_px=a.misalign_px if fusion else 0.0,
                     mod_drop=a.mod_drop if fusion else 0.0, temporal=a.temporal, aux=a.aux)
    ds_va = FrameSet(a.data, va, a.mode, align, temporal=a.temporal)
    dl_tr = DataLoader(ds_tr, a.bs, shuffle=True, num_workers=a.workers, pin_memory=amp, drop_last=True,
                       persistent_workers=a.workers > 0)
    dl_va = DataLoader(ds_va, a.bs, num_workers=a.workers, pin_memory=amp)
    model = build(a.mode, pretrained=not a.no_pretrained, temporal=a.temporal, aux=a.aux).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    per_ep = a.max_steps or len(dl_tr)
    total = [per_ep * a.epochs]          # mutable: shortened if the time budget requires it
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, total[0]) / total[0])))
    n_epochs = a.epochs
    t_start = time.time()
    scaler = torch.amp.GradScaler(enabled=amp)
    log, best = [], -1.0
    print(f"mode={a.mode} train={len(ds_tr)} val={len(ds_va)} device={dev}", flush=True)
    ep = 0
    while ep < n_epochs:
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for it, b in enumerate(dl_tr):
            if a.max_steps and it >= a.max_steps:
                break
            b = to_dev(b, dev)
            with torch.autocast(dev.type, enabled=amp):
                o = model(b["x"], b.get("x2"))
            loss, parts = loss_fn(o, b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            n += 1
            if it % 200 == 0:
                print(f"  ep{ep} it{it} loss {loss.item():.3f} {parts}", flush=True)
        dets = predict(model, dl_va, dev, amp)
        ap50 = evaluate_rows(va, dets, a.mode)
        log.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_ap50": ap50, "sec": time.time() - t0})
        print(f"epoch {ep} loss {tot / max(n, 1):.3f} val AP50 {ap50:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if ap50 > best:
            best = ap50
            torch.save({"model": model.state_dict(), "mode": a.mode, "epoch": ep, "val_ap50": ap50,
                        "temporal": a.temporal, "aux": a.aux}, f"{a.out}/best.pt")
        if ep == 0 and a.max_minutes:
            fit = int(a.max_minutes * 60 // (time.time() - t_start))
            if fit < n_epochs:
                n_epochs = max(2, fit)
                total[0] = per_ep * n_epochs
                print(f"time budget {a.max_minutes} min -> {n_epochs} epochs", flush=True)
        json.dump({"args": vars(a), "log": log, "best_val_ap50": best, "epochs_run": n_epochs},
                  open(f"{a.out}/train_log.json", "w"), indent=1)
        ep += 1


if __name__ == "__main__":
    main()
