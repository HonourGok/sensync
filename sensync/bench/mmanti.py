"""Real multi-UAV thermal video (MM-AntiUAV, 25 fps, 640x512, ~46 drones/frame, GT boxes with track ids): detector quality and causal association.
Usage: PYTHONPATH=. python bench/mmanti.py <dir with MM-AntiUAV/ and gt_files/> [video ids ...]
Detector: white top-hat + threshold + components; a component counts only if its top-hat PEAK is >= PEAK (drone-bright). Masks: the burned-in
"Channel 2" caption (fixed rectangle) and the black padding at the image edge (measured per video). Parameters were chosen on video 001 only
(by Opus' review, see FINDINGS step 4); 002-010 are held out. A fixed 10 px match radius is used everywhere.
Association: sensync StabilizeStage + AssociateTracksStage (identity pose, assumed intrinsics fx=fy=width).
Scores are given OFFLINE (assign: merged/pruned/early samples relabelled) and ONLINE (assign_online: what a real-time system would have output). Scores, truth used only here, ONE-TO-ONE (Hungarian per frame, a GT box can be matched by at most one row and vice versa):
  det P/R/F1; IDF1/IDP/IDR (track level: GT tracks and confirmed tracks are matched globally to maximise matched frames); ID switches
  (matched GT keeps the same confirmed id between consecutive matched frames); tracks per GT id.
"""
import json, os, sys
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sensync.registry import DRIVERS
from sensync.schema import ClockModel, Pose, Recording
from sensync.track.mot import AssociateTracksStage
from sensync.track.stabilize import StabilizeStage

K, THR, PEAK = 21, 25, 100
OSD = (588, 617, 470, 493)   # x0, x1, y0, y1 of the burned-in caption in 640x512 frames
R_MATCH = 10.0

def detect(g, valid):
    th = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K, K))), (3, 3), 0)
    _, bw = cv2.threshold(th, THR, 255, cv2.THRESH_BINARY)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bw)
    pk = np.zeros(n)
    np.maximum.at(pk, lab.ravel(), th.ravel())
    out = []
    for i in range(1, n):
        x, y = cen[i]
        if not (25 <= st[i][4] <= 1500 and pk[i] >= PEAK): continue
        if OSD[0] <= x <= OSD[1] and OSD[2] <= y <= OSD[3]: continue
        if not valid[int(min(max(y, 0), g.shape[0] - 1)), int(min(max(x, 0), g.shape[1] - 1))]: continue
        out.append((x, y, st[i][2], st[i][3]))
    return out

def valid_mask(first_frames):
    """pixels not in the black padding: rows/columns at the border whose median over frames is ~0 are padding (+4 px safety)."""
    m = np.median(np.stack(first_frames), axis=0)
    H, W = m.shape
    ok = np.ones((H, W), bool)
    for i in range(H):
        if m[i].mean() < 3 and (i < H // 4 or i > 3 * H // 4): ok[max(0, i - 4):i + 5, :] = False
    for j in range(W):
        if m[:, j].mean() < 3 and (j < W // 4 or j > 3 * W // 4): ok[:, max(0, j - 4):j + 5] = False
    return ok

def rec_from(rows, W, H, fps=25.0):
    t = np.array([r[0] for r in rows]) / fps
    tab = {"t_ns": np.round(t * 1e9).astype(np.int64), "u": np.array([r[1] for r in rows]), "v": np.array([r[2] for r in rows]),
           "w": np.array([r[3] for r in rows]), "h": np.array([r[4] for r in rows])}
    cfg = {"id": "ir", "driver": "thermal_camera", "reader": "npz", "path": "x", "time_unit": "ns", "pose": "unknown",
           "resolution": [W, H], "columns": {"t": "t_ns", "u": "u", "v": "v", "w": "w", "h": "h"}}
    s = DRIVERS[cfg["driver"]]().ingest(tab, cfg)
    s.pose = Pose(); s.clock = ClockModel(0.0, "given")
    return Recording(id="v", streams={"ir": s}, reference="ir"), tab

def score(rows, gt, assign):
    """rows: (frame,u,v,w,h) of the stream; gt: frame,id,x,y,w,h; assign: confirmed track id per row (-1 none)."""
    rows_f = np.array([r[0] for r in rows], int)
    by_row = {}
    for i, f in enumerate(rows_f): by_row.setdefault(int(f), []).append(i)
    by_gt = {}
    for j, r in enumerate(gt): by_gt.setdefault(int(r[0]), []).append(j)
    pairs = []                       # (row index, gt row index) one-to-one
    for f in set(by_row) & set(by_gt):
        ri, gj = by_row[f], by_gt[f]
        P = np.array([[rows[i][1], rows[i][2]] for i in ri]); G = np.array([[gt[j][2] + gt[j][4] / 2, gt[j][3] + gt[j][5] / 2] for j in gj])
        C = np.hypot(P[:, None, 0] - G[None, :, 0], P[:, None, 1] - G[None, :, 1])
        a, b = linear_sum_assignment(C)
        pairs += [(ri[x], gj[y]) for x, y in zip(a, b) if C[x, y] < R_MATCH]
    tp = len(pairs); nd, ng = len(rows), len(gt)
    # IDF1 over confirmed tracks: a (GT id, track id) pair is "matched" in a frame if the row of that track is one-to-one matched to that GT id
    gids = gt[:, 1].astype(int); cnt = {}
    for i, j in pairs:
        if assign[i] >= 0: cnt[(gids[j], int(assign[i]))] = cnt.get((gids[j], int(assign[i])), 0) + 1
    g_list = sorted({g for g, _ in cnt}); t_list = sorted({t for _, t in cnt})
    idtp = 0
    if cnt:
        M = np.zeros((len(g_list), len(t_list)))
        for (g, t), c in cnt.items(): M[g_list.index(g), t_list.index(t)] = c
        a, b = linear_sum_assignment(-M); idtp = int(M[a, b].sum())
    n_conf_rows = int((assign >= 0).sum()); n_gt_rows = ng
    idp = idtp / max(n_conf_rows, 1); idr = idtp / max(n_gt_rows, 1); idf1 = 2 * idtp / max(n_conf_rows + n_gt_rows, 1)
    # ID switches / tracks per GT
    seqs = {}
    for i, j in sorted(pairs, key=lambda p: rows[p[0]][0]):
        if assign[i] >= 0: seqs.setdefault(gids[j], []).append(int(assign[i]))
    sw = sum(sum(1 for a, b in zip(s[:-1], s[1:]) if a != b) for s in seqs.values())
    tpg = float(np.mean([len(set(s)) for s in seqs.values()])) if seqs else 0.0
    return dict(rows=nd, P=tp / max(nd, 1), R=tp / max(ng, 1), F1=2 * tp / max(nd + ng, 1), IDF1=idf1, IDP=idp, IDR=idr, sw=sw, tpg=tpg,
                conf=len(set(assign[assign >= 0].tolist())), fa_trk=int(((assign >= 0) & ~np.isin(np.arange(nd), [i for i, _ in pairs])).sum()))

def load_video(root, v):
    gt = np.loadtxt(f"{root}/gt_files/gt_{v}.txt", delimiter=","); cap = cv2.VideoCapture(f"{root}/MM-AntiUAV/MultiUAV-{v}.mp4")
    W, H = int(cap.get(3)), int(cap.get(4)); grays = []
    while True:
        ok, f = cap.read()
        if not ok: break
        grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    valid = valid_mask(grays[::25])
    det_rows = [(fi + 1, cx, cy, w, h) for fi, g in enumerate(grays) for (cx, cy, w, h) in detect(g, valid)]
    gt_rows = [(int(r[0]), r[2] + r[4] / 2, r[3] + r[5] / 2, r[4], r[5]) for r in gt]
    return gt, W, H, {"GT boxes": gt_rows, "detector": det_rows}

def run_tracking(rows, gt, W, H, kw):
    rec, tab = rec_from(rows, W, H)
    assert np.all(np.argsort(tab["t_ns"], kind="stable") == np.arange(len(rows)))
    StabilizeStage().run(rec)
    AssociateTracksStage(**kw).run(rec)
    return score(rows, gt, rec.mot.assign["ir"]), score(rows, gt, rec.mot.assign_online["ir"])

def fmt(m): return f"{m['P']:5.2f} {m['R']:5.2f} {m['F1']:5.2f} {m['IDF1']:5.2f} {m['IDP']:5.2f} {m['IDR']:5.2f} {m['sw']:6d} {m['tpg']:6.2f} {m['conf']:5d}"

if __name__ == "__main__":
    root = sys.argv[1]; vids = sys.argv[2:] or ["001"]
    kw = json.loads(os.environ.get("STAGE_KW", "{}"))
    if os.environ.get("SCAN"):   # parameter scan on ONE video (default_sigma_px x max_coast_s), detector rows only, offline IDF1
        gt, W, H, src = load_video(root, vids[0]); print("scan on video", vids[0], "(detector rows)")
        print(f"{'sigma':>5s} {'coast':>6s} {'IDF1 off':>9s} {'IDF1 on':>8s} {'ID sw':>6s} {'trk/GT':>7s}")
        for sg in (1.0, 1.5, 2.0, 3.0, 4.0):
            for cs in (0.5, 1.0, 2.0, 5.0, 60.0):
                off, on = run_tracking(src["detector"], gt, W, H, {**kw, "default_sigma_px": sg, "max_coast_s": cs})
                print(f"{sg:5.1f} {cs:6.1f} {off['IDF1']:9.2f} {on['IDF1']:8.2f} {off['sw']:6d} {off['tpg']:7.2f}", flush=True)
        sys.exit()
    print(f"{'video':5s} {'source':9s} {'mode':7s} {'P':>5s} {'R':>5s} {'F1':>5s} {'IDF1':>5s} {'IDP':>5s} {'IDR':>5s} {'ID sw':>6s} {'trk/GT':>6s} {'conf':>5s}")
    for v in vids:
        gt, W, H, src = load_video(root, v)
        for name, rows in src.items():
            off, on = run_tracking(rows, gt, W, H, kw)
            print(f"{v:5s} {name:9s} offline {fmt(off)}"); print(f"{v:5s} {name:9s} online  {fmt(on)}", flush=True)
