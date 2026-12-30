"""python train.py --root AVID --fold 0 --kind any --out RUNS [--minutes 25] [--step 2]"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import Avid, SEEN, UNSEEN
from model import AnySensor, decode, loss_fn

SETUPS = {"rgb": (1, 0), "ir": (0, 1), "concat": None, "any": None, "any_notransplant": None}


AMX = os.path.exists("/proc/cpuinfo") and "amx_bf16" in open("/proc/cpuinfo").read()     # half precision pays off on such CPUs only


def cast(dev):
    return torch.autocast(dev, torch.float16 if dev == "cuda" else torch.bfloat16, enabled=dev == "cuda" or AMX)


def crop(b, n):
    """One n x n window per sample, usually around a target: 3 times fewer pixels, the network is convolutional anyway."""
    c, H, W, out = n // 4, *b["mask"].shape[1:], []
    for j, m in enumerate(b["mask"]):
        t = m.nonzero()
        y, x = t[torch.randint(len(t), (1,))[0]].tolist() if len(t) and torch.rand(1) < 0.8 else (torch.randint(H, (1,)).item(), torch.randint(W, (1,)).item())
        y, x = (min(max(v - torch.randint(4, c - 4, (1,)).item(), 0), s - c) for v, s in ((y, H), (x, W)))
        out.append([b["x"][j][..., y * 4:y * 4 + n, x * 4:x * 4 + n]] + [b[k][j][..., y:y + c, x:x + c] for k in ("hm", "reg", "mask")])
    return {**b, **{k: torch.stack(v) for k, v in zip(("x", "hm", "reg", "mask"), zip(*out))}}


@torch.no_grad()
def predict(net, root, fold, cond, dev, only=None, step=1, bs=32, workers=2):
    d = Avid(root, [fold], False, step=step)
    d.condition = cond
    out = []
    for b in DataLoader(d, bs, num_workers=workers):
        p = b["present"].to(dev)
        if only:
            p = p * torch.tensor(only, device=dev, dtype=p.dtype)
        with cast(dev):
            o = net(b["x"].to(dev), p)
        r = decode(o).cpu().numpy()
        h = o["health"].float().sigmoid().cpu().numpy() if "health" in o else None
        out += [dict(video=d.items[int(i)][0], frame=d.items[int(i)][1], det=r[k], gt=b["gt"][k].numpy(),
                     health=None if h is None else h[k]) for k, i in enumerate(b["i"])]
    return out


def main():
    ap = argparse.ArgumentParser()
    a = ap.add_argument
    a("--root", required=True), a("--fold", type=int, default=0), a("--kind", choices=SETUPS, default="any"), a("--seed", type=int, default=0)
    a("--out", required=True), a("--minutes", type=float, default=25), a("--step", type=int, default=2), a("--bs", type=int, default=24)
    a("--workers", type=int, default=2), a("--max_steps", type=int, default=10 ** 9), a("--test_step", type=int, default=6), a("--scratch", action="store_true"), a("--crop", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    only = SETUPS[a.kind]
    faulty = a.kind in ("concat", "any", "any_notransplant")
    d = Avid(a.root, [f for f in range(4) if f != a.fold], True, a.step, 0.0 if a.kind == "any_notransplant" else 0.7,
             0.5 if faulty else 0.0, 0.15 if faulty else 0.0, a.seed)
    # every class, and within a class every video, is drawn equally often
    v = [x[0] for x in d.items]
    nv = {c: len(q) for c, q in d.by_class.items()}
    w = [1 / (nv[int("DRONE" in x)] * len(d.by_class[int("DRONE" in x)][x])) for x in v]
    net = AnySensor(kind="concat" if a.kind == "concat" else "any", pretrained=not a.scratch).to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    t0, step, log = time.time(), 0, []
    while True:
        s = torch.utils.data.WeightedRandomSampler(w, len(w), generator=torch.Generator().manual_seed(a.seed * 1000 + d.epoch))
        for b in DataLoader(d, a.bs, sampler=s, num_workers=a.workers, drop_last=True):
            frac = max((time.time() - t0) / (60 * a.minutes), step / a.max_steps)
            if frac >= 1:
                break
            for g in opt.param_groups:
                g["lr"] = 3e-4 * min(1, (step + 1) / 200) * 0.5 * (1 + np.cos(np.pi * frac))
            b = {k: q.to(dev) for k, q in (crop(b, a.crop) if a.crop else b).items()}
            p = b["present"] * (torch.tensor(only, device=dev, dtype=torch.float32) if only else 1)
            with cast(dev):
                o = net(b["x"], p)
            l = loss_fn(o, b, p)
            opt.zero_grad()
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            scaler.step(opt)
            scaler.update()
            step += 1
            log.append(l.item())
            if step % 50 == 0 or step == 10:
                print(f"{a.kind} f{a.fold} step {step} epoch {d.epoch} loss {np.mean(log[-50:]):.3f} {time.time() - t0:.0f}s", flush=True)
        if frac >= 1:
            break
        d.epoch += 1
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.out}/{a.kind}_f{a.fold}_s{a.seed}"
    net.eval()
    torch.save(net.state_dict(), tag + ".pt")
    conds = [None] + [(s, k) for s in ("rgb", "ir") for k in ("missing",) + SEEN + UNSEEN]
    if only:                                            # a single-sensor model only sees faults of its own sensor
        conds = [c for c in conds if c is None or c[0] == a.kind]
    res = {"clean" if c is None else "_".join(c): predict(net, a.root, a.fold, c, dev, only, a.test_step, workers=a.workers) for c in conds}
    np.save(tag + ".npy", np.array([res], dtype=object), allow_pickle=True)
    json.dump({"steps": step, "epochs": d.epoch, "loss": log[::20], "seconds": time.time() - t0}, open(tag + ".json", "w"))
    print("done", tag, step, "steps")


if __name__ == "__main__":
    main()
