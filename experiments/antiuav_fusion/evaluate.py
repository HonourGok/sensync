"""Detection metrics. One ground-truth box (or none) per frame; detections (k,5) x, y, w, h, score per frame."""
import numpy as np


def iou_one(dets, gt):
    d = np.asarray(dets, float).reshape(-1, 5)
    g = np.asarray(gt, float)
    x1 = np.maximum(d[:, 0], g[0])
    y1 = np.maximum(d[:, 1], g[1])
    x2 = np.minimum(d[:, 0] + d[:, 2], g[0] + g[2])
    y2 = np.minimum(d[:, 1] + d[:, 3], g[1] + g[3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum(d[:, 2] * d[:, 3] + g[2] * g[3] - inter, 1e-9)


def _match(dets, gts, thr):
    """Greedy per frame: highest-scoring detection with IoU>=thr is the true positive, all others false positives."""
    scores, tp = [], []
    n_gt = 0
    for d, g in zip(dets, gts):
        d = np.asarray(d, float).reshape(-1, 5)
        if g is not None:
            n_gt += 1
        if not len(d):
            continue
        o = np.argsort(-d[:, 4])
        d = d[o]
        hit = np.zeros(len(d), bool)
        if g is not None:
            ious = iou_one(d, g)
            j = np.where(ious >= thr)[0]
            if len(j):
                hit[j[0]] = True
        scores.append(d[:, 4])
        tp.append(hit)
    if not scores:
        return np.zeros(0), np.zeros(0, bool), n_gt
    return np.concatenate(scores), np.concatenate(tp), n_gt


def average_precision(dets, gts, thr=0.5):
    """VOC all-point AP over all frames (frames without a target only contribute false positives)."""
    s, tp, n_gt = _match(dets, gts, thr)
    if n_gt == 0:
        return float("nan")
    o = np.argsort(-s, kind="stable")
    tp = tp[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def frame_metrics(dets, gts, thr=0.5, score_thr=0.3):
    """Top-1 per frame at a fixed score threshold: recall (target found, IoU>=thr), false alarm rate on empty
    frames, and a per-frame accuracy (target frames: correct box; empty frames: no detection above threshold)."""
    found, fa, acc = [], [], []
    for d, g in zip(dets, gts):
        d = np.asarray(d, float).reshape(-1, 5)
        top = d[np.argmax(d[:, 4])] if len(d) else None
        on = top is not None and top[4] >= score_thr
        if g is not None:
            ok = on and iou_one(top[None], g)[0] >= thr
            found.append(ok)
            acc.append(ok)
        else:
            fa.append(on)
            acc.append(not on)
    return {"recall_top1": float(np.mean(found)) if found else float("nan"),
            "false_alarm_empty": float(np.mean(fa)) if fa else float("nan"),
            "frame_acc": float(np.mean(acc)), "n_target": len(found), "n_empty": len(fa)}


def summarize(dets, gts, rows=None):
    out = {"AP50": average_precision(dets, gts, 0.5), "AP25": average_precision(dets, gts, 0.25)}
    out.update(frame_metrics(dets, gts))
    if rows is not None:
        subsets = {"day": lambda r: not r["night"], "night": lambda r: r["night"]}
        for a in ("TC", "LI", "LR", "FM", "SV", "OV"):
            subsets[a] = (lambda a: lambda r: a in r["attrs"])(a)
        out["subsets"] = {}
        for k, f in subsets.items():
            idx = [i for i, r in enumerate(rows) if f(r)]
            if idx and any(gts[i] is not None for i in idx):
                d, g = [dets[i] for i in idx], [gts[i] for i in idx]
                out["subsets"][k] = {"n": len(idx), "AP50": average_precision(d, g, 0.5),
                                     "AP25": average_precision(d, g, 0.25), **frame_metrics(d, g)}
    return out
