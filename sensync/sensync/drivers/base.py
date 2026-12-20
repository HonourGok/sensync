"""Sensor driver interface.

A driver knows what a sensor *means*: how its measurements map to a canonical
representation, how a world point would be measured (used by the synthetic
generator, so synthetic and real data go through the same code), and which
sensor-frame line-of-sight it observes (used for extrinsic-free alignment).

To add a new sensor: subclass SensorDriver, implement ingest / measure / los,
and decorate with @DRIVERS.register("name").
"""
from __future__ import annotations

import numpy as np

from ..schema import Stream

_UNIT_TO_NS = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1.0}


def to_ns(arr, unit: str) -> np.ndarray:
    a = np.asarray(arr)
    if unit == "ns" and a.dtype.kind in "iu":
        return a.astype(np.int64)
    if unit not in _UNIT_TO_NS:
        raise ValueError(f"time_unit must be one of {sorted(_UNIT_TO_NS)}, got '{unit}'")
    return np.round(a.astype(float) * _UNIT_TO_NS[unit]).astype(np.int64)


class SensorDriver:
    name = "base"
    default_columns: dict[str, str] = {}
    default_time_unit = "ns"

    # --- real / recorded data ------------------------------------------------
    def ingest(self, table: dict, cfg: dict) -> Stream:  # pragma: no cover - interface
        raise NotImplementedError

    def los(self, stream: Stream) -> np.ndarray:  # pragma: no cover - interface
        """Unit line-of-sight vectors (N,3) in the sensor frame, one per sample."""
        raise NotImplementedError

    # --- synthetic data ------------------------------------------------------
    def measure(self, spec, pos_world: np.ndarray, rng: np.random.Generator):  # pragma: no cover
        """Return (keep_mask, table_columns) for target world positions (N,3)."""
        raise NotImplementedError

    # --- helpers -------------------------------------------------------------
    def _time_column(self, table, cols):
        """Raw time column and a mask of rows whose time is usable (NaN/empty cells are not)."""
        traw = np.asarray(table[cols["t"]])
        if traw.dtype.kind == "f":
            return traw, np.isfinite(traw)
        if traw.dtype.kind in "iu":
            return traw, np.ones(len(traw), dtype=bool)
        raise ValueError(f"time column '{cols['t']}' is not numeric (dtype {traw.dtype})")

    def _to_ns(self, traw, cfg):
        return to_ns(traw, cfg.get("time_unit", self.default_time_unit))

    def _sort_and_clean(self, t_ns, arrays: dict, warnings: list):
        order = np.argsort(t_ns, kind="stable")
        if not np.all(order == np.arange(len(order))):
            warnings.append("timestamps were not sorted; sorted them")
        t_ns = t_ns[order]
        arrays = {k: v[order] for k, v in arrays.items()}
        # Repeated timestamps with different values are real samples (multi-point radar scans, event ties):
        # keep them. Only rows identical to the previous row (same time and same values) are dropped.
        tie = np.concatenate([[False], np.diff(t_ns) == 0])
        same = tie.copy()
        for v in arrays.values():
            eq = np.concatenate([[False], np.all(v[1:] == v[:-1], axis=tuple(range(1, v.ndim)))]) if v.ndim > 1 \
                else np.concatenate([[False], v[1:] == v[:-1]])
            same &= eq
        if same.any():
            warnings.append(f"{int(same.sum())} exactly duplicated rows dropped")
            t_ns = t_ns[~same]
            arrays = {k: v[~same] for k, v in arrays.items()}
        n_tie = int(np.sum(np.concatenate([[False], np.diff(t_ns) == 0])))
        if n_tie:
            warnings.append(f"{n_tie} samples share a timestamp with another sample; kept (multi-point scans?)")
        if len(t_ns) == 0:
            raise ValueError("no valid samples left after cleaning")
        return t_ns, arrays
