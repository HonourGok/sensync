"""Radar detector on real MMAUD V1 data (Mavic2, Mavic3). Needs the raw folders: python bench/radar_real.py [mmaud_raw_dir]
Prints, per sequence and static-map method: detections, correct (<1 m from ground truth), share of scans where the target is
inside the estimated field of view, recall given visible, detections outside the FOV, and the estimated clock lag.
The rigid radar->GT transform is fitted on the OTHER sequence (and lag-corrected) so the score is not fitted on itself;
the detector parameters were still chosen on these sequences (optimistic)."""
import glob, os, sys
import numpy as np
from sensync.detect import detect_scans, estimate_fov, estimate_lag, fit_rigid, in_fov

root = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/mmaud_raw"
def load(seq, mod):
    fs = sorted(glob.glob(f"{root}/V1/filesystem_format/{seq}/{mod}/*.npy"), key=lambda f: float(os.path.basename(f)[:-4]))
    return np.array([float(os.path.basename(f)[:-4]) for f in fs]), [np.load(f, allow_pickle=False) for f in fs]
D = {}
for seq in ("Mavic2", "Mavic3"):
    tg, G = load(seq, "ground_truth"); tr, R = load(seq, "radar_enhance_pcl")
    t0 = tg[0]; ns = np.round((tr - t0) * 1e9).astype(np.int64)
    D[seq] = dict(tg=tg - t0, G=np.array(G), tr=tr - t0, ns=np.concatenate([np.full(len(r), n) for r, n in zip(R, ns)]),
                  xyz=np.concatenate(R).astype(float), nsc=len(tr))
gt_at = lambda d, t: np.column_stack([np.interp(t, d["tg"], d["G"][:, k]) for k in range(3)])
res = {}
for method in ("global", "blocks"):
    for seq, d in D.items():
        t, c, n = detect_scans(d["ns"], d["xyz"], static=method)
        res[(method, seq)] = (t / 1e9, c)
# lag and transform per sequence (own detections, own GT), then cross-applied
LAG, TF = {}, {}
for seq, d in D.items():
    ts, c = res[("blocks", seq)]
    r = estimate_lag(ts, c, d["tg"], d["G"], lags=np.arange(-2.5, 2.51, 0.1))
    LAG[seq] = r["lag_s"]
    R_, t_, e, keep = fit_rigid(c, gt_at(d, ts - r["lag_s"]))
    TF[seq] = (R_, t_)
    print(f"{seq}: estimated lag {r['lag_s']:+.1f} s; inliers {r['inliers']}/{len(ts)}; curve (lag:inliers) "
          + " ".join(f"{l:+.1f}:{k}" for l, k, m in r["curve"][::3]))
print(f"{'seq':7s} {'static':7s} {'dets':>5s} {'correct':>8s} {'prec':>5s} {'target in FOV':>14s} {'recall|FOV':>11s} {'det outside FOV':>16s}")
for method in ("global", "blocks"):
    for seq, d in D.items():
        other = "Mavic3" if seq == "Mavic2" else "Mavic2"
        R_, t_ = TF[other]                                 # transform from the other sequence: gt = R det + t
        ts, c = res[(method, seq)]
        gt = gt_at(d, ts - LAG[seq]); err = np.linalg.norm(c @ R_.T + t_ - gt, axis=1)
        fov = estimate_fov(d["xyz"])
        Rinv = R_.T                                       # GT -> radar frame
        g_all = (gt_at(d, d["tr"] - LAG[seq]) - t_) @ R_  # row-vector form of R_.T @ (g - t_)
        vis = in_fov(fov, g_all)
        g_det = (gt - t_) @ R_
        good = err < 1.0
        # recall among scans where the target is inside the FOV: nearest detection scan index
        idx = np.searchsorted(d["tr"], ts)
        hit = np.zeros(d["nsc"], bool); hit[np.clip(idx, 0, d["nsc"] - 1)[good]] = True
        print(f"{seq:7s} {method:7s} {len(ts):5d} {good.sum():8d} {good.mean():5.2f} {vis.mean():14.2f} {hit[vis].mean():11.2f} {(~in_fov(fov, g_det)).sum():16d}")
