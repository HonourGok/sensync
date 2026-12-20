"""Several targets seen by the same sensors (+ false alarms) at measurement level, with the truth identity of every row.

Rows of one sensor sample (same time) are the detections of all targets inside its field of view; the order of the
rows carries no identity. `gt[sid][i]` is the true target index of row i (-1 = false alarm) -- used ONLY for scoring.
Radar is left out (its alignment is not reliable yet).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..registry import DRIVERS
from ..schema import Recording
from .synthetic import T_START, default_suite


@dataclass
class MultiSim:
    tables: dict
    cfgs: dict
    specs: dict
    trajs: list
    gt: dict
    duration_s: float
    reference: str = "ev1"

    def true_los_ref(self, k, t_ref_aligned_s):
        d = self.specs[self.reference].pose.apply(self.trajs[k](np.asarray(t_ref_aligned_s) - T_START))
        return d / np.linalg.norm(d, axis=1, keepdims=True)


def simulate_multi(trajs, duration_s, seed=0, specs=None, false_alarms_per_s=0.6) -> MultiSim:
    rng = np.random.default_rng(seed + 5000)
    specs = specs or {k: v for k, v in default_suite().items() if k != "rad1"}
    tables, cfgs, gts = {}, {}, {}
    for sid, spec in specs.items():
        drv = DRIVERS[spec.driver]()
        step = 1.0 / spec.rate_hz
        t_rel = np.arange(rng.uniform(0, step), duration_s, step)
        jit = rng.normal(0.0, spec.jitter_s, t_rel.shape)
        rows = []
        for k, tr in enumerate(trajs):
            keep, cols = drv.measure(spec, tr(t_rel), rng)
            idx = np.where(keep)[0]
            rows.append((idx, cols["u"], cols["v"], cols.get("w", np.zeros(len(idx))), cols.get("h", np.zeros(len(idx))), np.full(len(idx), k)))
        K = spec.intrinsics
        nfa = rng.random(len(t_rel)) < false_alarms_per_s / spec.rate_hz  # per SECOND per sensor, not per sample
        ia = np.where(nfa)[0]
        rows.append((ia, rng.uniform(0, K.width, len(ia)), rng.uniform(0, K.height, len(ia)), np.zeros(len(ia)), np.zeros(len(ia)), np.full(len(ia), -1)))
        idx = np.concatenate([r[0] for r in rows])
        u, v, w, h, g = (np.concatenate([r[i] for r in rows]) for i in range(1, 6))
        t_sens = spec.time_model.to_sensor(T_START + t_rel[idx]) + jit[idx]
        t_ns = np.round(t_sens * 1e9).astype(np.int64)
        o = np.argsort(t_ns, kind="stable")
        tables[sid] = {"t_ns": t_ns[o], "u": u[o], "v": v[o], "w": w[o], "h": h[o]}
        gts[sid] = g[o]
        cfgs[sid] = {"id": sid, "driver": spec.driver, "reader": "npz", "path": f"{sid}.npz", "time_unit": "ns", "pose": "unknown",
                     "intrinsics": K.to_dict(), "columns": {"t": "t_ns", "u": "u", "v": "v", "w": "w", "h": "h"}}
    return MultiSim(tables, cfgs, specs, list(trajs), gts, duration_s)


def build_recording_multi(sim: MultiSim) -> Recording:
    streams = {}
    for sid, table in sim.tables.items():
        s = DRIVERS[sim.cfgs[sid]["driver"]]().ingest(table, sim.cfgs[sid])
        assert s.n == len(sim.gt[sid]), "driver dropped rows: truth ids would no longer line up"
        streams[sid] = s
    return Recording(id="multi", streams=streams, reference=sim.reference)
