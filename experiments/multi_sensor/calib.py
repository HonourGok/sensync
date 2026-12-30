"""Sensor -> Leica transform and clock lag. The rig did not move between the five V1 flights, so the transform used on a flight is fitted on the OTHER four."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot


def rigid(a, b):
    """R, t with b = R a + t (least squares)."""
    ma, mb = a.mean(0), b.mean(0)
    u, _, v = np.linalg.svd((a - ma).T @ (b - mb))
    d = np.diag([1, 1, np.sign(np.linalg.det(v.T @ u.T))])
    r = v.T @ d @ u.T
    return r, mb - r @ ma


def gt_at(T, G, t, gap=0.6):
    i = np.clip(np.searchsorted(T, t), 1, len(T) - 1)
    d = T[i] - T[i - 1]
    w = np.clip((t - T[i - 1]) / d, 0, 1)[:, None]
    return G[i - 1] * (1 - w) + G[i] * w, (t >= T[0]) & (t <= T[-1]) & (d < gap)


def fit(sets, yaw=162.0, lags=np.arange(-1.0, 1.01, 0.05)):
    """sets: [(t, xyz, T, G)]. Trimmed alternating fit from a rough yaw; the lag with the most and closest points within 0.5 m wins."""
    best = None
    for L in lags:
        a, b = [], []
        for t, x, T, G in sets:
            g, ok = gt_at(T, G, t - L)
            a.append(x[ok]), b.append(g[ok])
        a, b = np.concatenate(a), np.concatenate(b)
        r, tr = Rot.from_euler("z", yaw, degrees=True).as_matrix(), np.zeros(3)
        for lim in (3, 2, 1.5, 1, 0.7, 0.5, 0.5, 0.5):
            e = np.linalg.norm(a @ r.T + tr - b, axis=1)
            if (e < lim).sum() < 20:
                break
            r, tr = rigid(a[e < lim], b[e < lim])
        e = np.linalg.norm(a @ r.T + tr - b, axis=1)
        k = (e < 0.5).sum()
        c = np.maximum(0.5 - e, 0).sum()                    # many close points AND close: a slow target fits several lags by count alone
        if best is None or c > best["fit"]:
            best = {"fit": float(c), "lag": float(L), "R": r, "t": tr, "n": int(k), "of": len(e), "med": float(np.median(e[e < 0.5])) if k else np.nan}
    return best
