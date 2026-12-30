"""Asynchronous 3D tracker over any subset of the four sensors, with pairwise self check and repair."""
from collections import deque

import numpy as np

import calib
from data import S3D, SENSORS

Q, GATE3, GATE2, DEAD, WIDE = 2.0, 16.3, 13.8, 3.0, 2.5
SIG = 0.6            # a track vaguer than this (m) is no witness
PLAIN_S = {"avia": 0.25, "mid": 0.25, "radar": 0.25}
CAM_S, CLUTTER3, CLUTTER2 = 25.0, 1e-3, 1e-5


class Track:
    def __init__(s, t, z, sig, k):
        s.t, s.x, s.P = t, np.r_[z, 0, 0, 0], np.diag([sig ** 2] * 3 + [9.0] * 3)
        s.score, s.hits, s.last = 0.0, 1, {k: t}

    def at(s, t):
        d = t - s.t
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * d
        G = np.r_[np.eye(3) * d * d / 2, np.eye(3) * d]
        return F @ s.x, F @ s.P @ F.T + G @ G.T * Q ** 2

    def move(s, t):
        if t > s.t:
            s.x, s.P = s.at(t)
            s.t = t

    def sigma(s, P=None):
        return float(np.sqrt(np.linalg.eigvalsh((s.P if P is None else P)[:3, :3])[-1]))


class Filter:
    """A handful of competing tracks; the best confirmed one is the answer."""

    def __init__(s, cam, learned):
        s.cam, s.learned, s.T = cam, learned, []

    def step(s, k, t, Z, p, sg):
        for q in s.T:
            q.move(t)
            q.score *= 0.98
        free = np.ones(len(Z), bool)
        for q in sorted(s.T, key=lambda a: -a.score):
            if k == "cam":
                h = s.cam(q.x[:3])[0]
                e = 1e-3
                H = np.zeros((2, 6))
                for i in range(3):
                    d = q.x[:3].copy()
                    d[i] += e
                    H[:, i] = (s.cam(d)[0] - h) / e
                R, gate, lam = [np.eye(2) * CAM_S ** 2] * len(Z), GATE2, CLUTTER2
            else:
                h, H, gate, lam = q.x[:3], np.eye(3, 6), GATE3, CLUTTER3
                R = [np.eye(3) * v ** 2 for v in sg]
            y = Z - h
            S = [H @ q.P @ H.T + r for r in R]
            Si = [np.linalg.inv(a) for a in S]
            d2 = np.array([v @ a @ v for v, a in zip(y, Si)])
            ok = d2 < gate
            if not ok.any():
                q.score -= 0.1
                continue
            m = y.shape[1]
            like = np.array([np.exp(-d / 2) / np.sqrt((2 * np.pi) ** m * np.linalg.det(a)) for d, a in zip(d2, S)])
            if s.learned:
                b = np.where(ok, p / (1 - p) * like / lam, 0) * 0.2
                b0 = 1.0
                q.score += float(np.clip(np.log1p(b.sum()), 0, 3)) * float(p[ok].max())
                b = b / (b0 + b.sum())
            else:
                b = np.zeros(len(Z))
                b[np.argmin(np.where(ok, d2, np.inf))] = 1.0
                q.score += 1.0
            use = b > 1e-3
            if not use.any():
                continue
            i = int(np.argmax(b))
            K = q.P @ H.T @ Si[i]
            v = (b[use, None] * y[use]).sum(0)
            J = np.eye(6) - K @ H
            Pc = J @ q.P @ J.T + K @ R[i] @ K.T
            B = b.sum()
            sp = (b[use, None, None] * np.einsum("ni,nj->nij", y[use], y[use])).sum(0) - np.outer(v, v)
            q.x = q.x + K @ v
            q.P = (1 - B) * q.P + B * Pc + K @ sp @ K.T
            q.P = (q.P + q.P.T) / 2
            if B > 0.5:
                q.hits += 1
                q.last[k] = t
            free &= ~ok
        if k != "cam":
            for i in np.flatnonzero(free):
                if s.learned and p[i] < 0.3:
                    continue
                q = Track(t, Z[i], max(sg[i], 0.2), k)
                q.score = float(p[i]) if s.learned else 0.5
                s.T.append(q)
        keep = []
        for q in sorted(s.T, key=lambda a: -a.score):
            if t - max(q.last.values()) > (DEAD if q.hits > 2 else 1.0) or q.sigma() > WIDE and q.hits > 1:
                continue
            if any(np.linalg.norm(q.x[:3] - r.x[:3]) < 0.5 for r in keep):
                continue
            keep.append(q)
        s.T = keep[:6]

    def best(s, t):
        c = [q for q in s.T if q.hits >= 3 and t - max(q.last.values()) <= DEAD]
        if not c:
            return None
        q = max(c, key=lambda a: a.score)
        x, P = q.at(t) if t > q.t else (q.x, q.P)
        sg = q.sigma(P)
        return (x, sg, q) if sg < WIDE else None


LIMIT = {"avia": 0.8, "mid": 0.8, "radar": 0.8, "cam": 20.0}          # metres; pixels for the camera

FAR = {"avia": 5.0, "mid": 5.0, "radar": 5.0, "cam": 180.0}             # farther than this it is simply looking at something else


class Council:
    """Who disagrees with whom. Each 3D sensor keeps a track of its own; every reading of sensor i is compared with the track of each other
    sensor j. One conflicting pair proves that something is broken but not which of the two; a third sensor decides. Without a third
    opinion nobody is set aside, the answer is only marked as disputed."""
    KEEP, AGE, NEED = 25, 60.0, 12

    def __init__(s, sensors, cam):
        s.sensors, s.cam, s.r, s.same, s.prev = sensors, cam, {}, dict.fromkeys(sensors, 0), {}
        s.own = {k: Filter(cam, True) for k in sensors if k != "cam"}

    def repeat(s, k, Z):
        """The very same numbers again and again: no working sensor does that."""
        q = s.prev.get(k)
        s.same[k] = s.same[k] + 1 if q is not None and q.shape == Z.shape and np.array_equal(q, Z) else 0
        s.prev[k] = Z.copy()
        return s.same[k] >= 3

    def residual(s, k, x, Z, p):
        """Closest believable reading of k to the state x: (reading, expected, expected per second)."""
        if k == "cam":
            h = s.cam(np.array([x[:3], x[:3] + 0.1 * x[3:]]))
            return (Z[0], h[0], (h[1] - h[0]) / 0.1) if np.linalg.norm(Z[0] - h[0]) < FAR[k] else None
        good = np.flatnonzero(p >= 0.3)
        if not len(good):
            return None
        d = np.linalg.norm(Z[good] - x[:3], axis=1)
        return (Z[good[np.argmin(d)]], x[:3].copy(), x[3:].copy()) if d.min() < FAR[k] else None

    def hear(s, k, t, Z, p, sg):
        for j, f in s.own.items():
            b = f.best(t) if j != k else None
            if b and b[1] < SIG:
                e = s.residual(k, b[0], Z, p)
                if e:
                    s.r.setdefault((k, j), deque(maxlen=s.KEEP)).append((t, (e[0] - e[1]) / LIMIT[k]))
        if k in s.own:
            s.own[k].step(k, t, Z, p, sg)

    def edges(s, t):
        """{pair: (in conflict?, since when, times of the evidence)} for pairs with enough recent evidence. A conflict is a steady offset
        (the median VECTOR is off): a camera that briefly follows a bird scatters, a sensor that moved does not."""
        e = {}
        for (i, j), q in s.r.items():
            v = [a for a in q if t - a[0] < s.AGE]
            if len(v) >= s.NEED:
                u, d = np.array([a[0] for a in v]), np.array([a[1] for a in v])
                off = np.linalg.norm(np.median(d, 0)) > 1 and np.mean(np.linalg.norm(d, axis=1) > 1) > 0.6
                e.setdefault(frozenset((i, j)), []).append((bool(off), float(u[np.argmax(np.linalg.norm(d, axis=1) > 1)]), u))
        return {p: max(v, key=lambda a: a[0]) for p, v in e.items()}

    def verdict(s, t):
        """(sensors to set aside, disputed?). Blamed is the sensor in most conflicts; on a tie, the one nobody has vouched for since the
        conflict began, if somebody has vouched for the other."""
        e, out = s.edges(t), set()
        while True:
            c = {p: v for p, v in e.items() if v[0] and not p & out}
            if not c:
                return out, False
            since = min(v[1] for v in c.values())
            bad = {k: sum(k in p for p in c) for k in s.sensors}
            good = {k: sum(k in p and not v[0] and not p & out and (v[2] >= since).sum() >= 5 for p, v in e.items()) for k in s.sensors}
            o = sorted((k for k in s.sensors if bad[k]), key=lambda k: (bad[k], -good[k]), reverse=True)
            if bad[o[0]] > bad[o[1]] or (good[o[0]] == 0 and good[o[1]] > 0):
                out.add(o[0])
            else:
                return out, True

    def vouched(s, k, since, t):
        """Has somebody agreed with k since then? Evidence that merely grew old clears nobody."""
        return any(k in p and not v[0] and (v[2] >= since).sum() >= 5 for p, v in s.edges(t).items())


def repair(k, r, cam):
    """Which clock lag and which rigid move would make the readings of a set-aside sensor agree with the trusted track?
    r: [(t, reading, expected, expected per second)]. Fitted on the older 2/3, accepted only if it explains the newest 1/3."""
    if len(r) < 20:
        return None
    z, x, v = (np.array([a[i] for a in r]) for i in (1, 2, 3))
    n, lim, best = len(z) * 2 // 3, LIMIT[k], None
    for L in np.arange(-10, 11) / 10:
        y = x - v * L                                       # where the target was when the reading was really taken
        for cost, kind in enumerate(("time", "move", "rigid")):
            R, o = np.eye(z.shape[1]), np.zeros(z.shape[1])
            if kind == "move":
                o = np.median(y[:n] - z[:n], 0)
            elif kind == "rigid":
                if k == "cam" or np.linalg.svd(z[:n] - z[:n].mean(0), compute_uv=False)[1] / np.sqrt(n) < 0.7:
                    continue
                R, o = calib.rigid(z[:n], y[:n])
            e = float(np.median(np.linalg.norm(z[n:] @ R.T + o - y[n:], axis=1)))
            c = e + (0.05 * cost + 0.05 * abs(L)) * lim
            if best is None or c < best[0]:
                best = (c, e, (L, R, o))
    return best[2] if best[1] < 0.45 * lim else None


def run(meas, cam, grid, sensors=SENSORS, learned=True, check=False, log=None):
    """meas[k]: t, z (3D in Leica frame or pixels), and p, s, n for the 3D sensors. Returns {t: (x, sigma, recent sensors, disputed?)}."""
    ev = []
    for k in sensors:
        t = meas[k]["t"]
        if len(t):
            u, i = np.unique(t, return_index=True)
            i = np.append(i, len(t))
            ev += [(a, 1, k, slice(b, c)) for a, b, c in zip(u, i[:-1], i[1:])]
    ev += [(t, 2, None, None) for t in grid]
    ev.sort(key=lambda e: (e[0], e[1]))
    main, C, out = Filter(cam, learned), Council(sensors, cam), {}
    aside, when, fix, mem, disputed = set(), {}, {}, {k: deque(maxlen=60) for k in sensors}, False

    def note(*a):
        if log is not None:
            log.append(a)
    for t, typ, k, sl in ev:
        if typ == 2:
            b = main.best(t)
            if b:
                out[t] = (b[0][:3].copy(), b[1], frozenset(q for q, a in b[2].last.items() if t - a <= 1.0), disputed)
            continue
        c = meas[k]
        Z = c["z"][sl]
        if k == "cam":
            p, sg = np.full(len(Z), 0.8), np.zeros(len(Z))
        elif learned:
            p, sg = c["p"][sl], c["s"][sl]
        else:
            i = int(np.argmax(c["n"][sl])) if k != "radar" else 0
            p, sg = np.full(len(Z), 0.5), np.full(len(Z), PLAIN_S[k])
        if check:
            if C.repeat(k, Z):
                if C.same[k] == 3:
                    note(t, k, "frozen")
                continue
            C.hear(k, t, Z, p, sg)
            new, disputed = C.verdict(t)
            if not new - aside:                             # nobody else took the blame: stay aside until vouched for
                new |= {q for q in aside if not C.vouched(q, when[q], t)}
            for q in new - aside:
                note(t, q, "set aside")
                mem[q].clear()
                when[q] = t
                main.T = [a for a in main.T if any(j not in new and t - v < DEAD for j, v in a.last.items())]
            for q in aside - new:
                note(t, q, "trusted again")
                fix.pop(q, None)
            aside = new
            if k in aside:
                b = main.best(t)
                if b and b[1] < SIG and any(j != k and t - a < 1.0 for j, a in b[2].last.items()):
                    e = C.residual(k, b[0], Z, p)
                    if e:
                        mem[k].append((t, *e))
                        f = repair(k, mem[k], cam)
                        if f and k not in fix:
                            note(t, k, f"repaired: lag {f[0]:.1f} s, move {np.round(f[2], 2).tolist()}")
                        if f:
                            fix[k] = f
                if k not in fix:
                    continue
                L, R, o = fix[k]
                Z = Z @ R.T + o
                if L and b:                                 # carry the reading along the track instead of rewinding the filter
                    v = b[0][3:]
                    Z = Z + L * (v if k != "cam" else (cam(b[0][:3] + v * 0.1)[0] - cam(b[0][:3])[0]) / 0.1)
                sg = sg * 1.5
        main.step(k, t, Z, p, sg)
    return out
