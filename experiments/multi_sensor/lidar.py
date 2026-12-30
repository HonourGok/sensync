"""python lidar.py DATA OUT KIND SEQ... : drone candidates from one LiDAR (livox_avia or lidar_360), no learning, no ground truth.

Points inside a voxel that is occupied in many time blocks are scenery and dropped; what is left in a sweep is grouped into clusters.
Every cluster is kept (not just the best one): deciding which one is the drone is the tracker's job."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

NEAR, FAR, VOX, BLOCKS, BUSY, JOIN, TOP = 1.0, 45.0, 0.4, 20, 0.45, 0.7, 6


def sweeps(d):
    f = sorted((x for x in os.listdir(d) if x.endswith(".npy")), key=lambda x: float(x[:-4]))

    def one(x):
        p = np.load(f"{d}/{x}").reshape(-1, 3)
        r = np.linalg.norm(p, axis=1)
        return p[(r > NEAR) & (r < FAR)].astype(np.float32)
    with ThreadPoolExecutor(4) as ex:
        return np.array([float(x[:-4]) for x in f]), list(ex.map(one, f))


def key(p):
    k = np.floor(p / VOX).astype(np.int64) + 512
    return (k[:, 0] << 20) | (k[:, 1] << 10) | k[:, 2]


def scenery(t, P):
    """Sorted voxel keys that hold points in at least BUSY of the BLOCKS equal time blocks (a hovering drone fills only a few), plus neighbours."""
    b = np.minimum(((t - t[0]) / (t[-1] - t[0] + 1e-9) * BLOCKS).astype(int), BLOCKS - 1)
    U = [np.unique(np.concatenate([key(P[i]) for i in np.flatnonzero(b == j)])) if (b == j).any() else np.zeros(0, np.int64) for j in range(BLOCKS)]
    k, n = np.unique(np.concatenate(U), return_counts=True)
    k = k[n >= BUSY * BLOCKS]
    nb = [(a << 20) + (c << 10) + e for a in (-1, 0, 1) for c in (-1, 0, 1) for e in (-1, 0, 1)]
    return np.unique((k[:, None] + np.array(nb)).ravel()) if len(k) else k


def clusters(p):
    if not len(p):
        return []
    q = cKDTree(p).query_pairs(JOIN, output_type="ndarray")
    _, c = connected_components(coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(p),) * 2), directed=False)
    n = np.bincount(c)
    return [(p[c == i], n[i]) for i in np.argsort(-n)[:TOP]]


def detect(t, P):
    S, out = scenery(t, P), []
    for ti, p in zip(t, P):
        if len(p) and len(S):
            k = key(p)
            p = p[S[np.minimum(np.searchsorted(S, k), len(S) - 1)] != k]
        if len(p) > 4000:
            p = p[np.random.default_rng(0).choice(len(p), 4000, replace=False)]
        for q, n in clusters(p):
            out.append([ti, *(np.median(q, 0)), n, *(np.ptp(q, axis=0))])
    return np.array(out).reshape(-1, 8), len(S)


if __name__ == "__main__":
    data, out, kind = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    for s in sys.argv[4:]:
        t, P = sweeps(f"{data}/{s}/{kind}")
        D, ns = detect(t, P)
        np.savez(f"{out}/{kind}_{s}.npz", t=D[:, 0], xyz=D[:, 1:4], n=D[:, 4], size=D[:, 5:], sweeps=t)
        print(s, kind, len(t), "sweeps", ns, "scenery voxels", len(D), "candidates, sweeps with one:", len(np.unique(D[:, 0])), flush=True)
