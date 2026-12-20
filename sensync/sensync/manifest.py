"""Recording manifest (YAML) -> Recording.

Example:
    recording: flight_01
    reference: ev1
    streams:
      - id: ev1
        reader: npz            # file format
        path: ev1.npz
        driver: event_camera   # sensor semantics
        time_unit: ns
        columns: {t: t_ns, u: u, v: v}
        intrinsics: {fx: 260, fy: 260, cx: 173, cy: 130, width: 346, height: 260}
        pose: unknown          # unknown quantities are estimated by later stages
"""
from __future__ import annotations

from pathlib import Path

import yaml

from . import drivers, readers  # noqa: F401  (register built-ins)
from .registry import DRIVERS, READERS
import numpy as np

from .schema import Box2DLabels, ClockModel, Recording


_TOP_KEYS = {"recording", "reference", "streams"}
_STREAM_KEYS = {"id", "reader", "path", "reader_args", "driver", "kind", "time_unit", "columns", "intrinsics",
                "pose", "resolution", "clock_offset_s", "clock_drift_ppm", "clock_t_ref_ns", "labels"}


def _check_keys(where, d, allowed):
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise ValueError(f"unknown key(s) {unknown} in {where}; allowed: {sorted(allowed)}")


def load_manifest(path) -> Recording:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    _check_keys("manifest", cfg, _TOP_KEYS)
    for sc in cfg["streams"]:
        _check_keys(f"stream '{sc.get('id', '?')}'", sc, _STREAM_KEYS)
    base = path.parent
    streams = {}
    warnings: list[str] = []
    for sc in cfg["streams"]:
        sid = sc["id"]
        if sid in streams:
            raise ValueError(f"duplicate stream id '{sid}' in manifest")
        table = READERS[sc["reader"]](base / sc["path"], **sc.get("reader_args", {}))
        driver = DRIVERS[sc["driver"]]()
        stream = driver.ingest(table, {**sc, "_base_dir": str(base)})
        stream.meta["source_cfg"] = {**sc, "path": str((base / sc["path"]).resolve())}
        if ("clock_drift_ppm" in sc or "clock_t_ref_ns" in sc) and "clock_offset_s" not in sc:
            raise ValueError(f"[{sid}] clock_drift_ppm / clock_t_ref_ns need clock_offset_s (a drift without an offset would be ignored)")
        if "clock_offset_s" in sc:
            stream.clock = ClockModel(float(sc["clock_offset_s"]), "given", float(sc.get("clock_drift_ppm", 0.0)) * 1e-6,
                                      int(sc.get("clock_t_ref_ns", stream.t_ns[0] if len(stream.t_ns) else 0)))
        for w in stream.meta.get("warnings", []):
            warnings.append(f"[{sid}] {w}")
        streams[sid] = stream
    labels = {}
    for sc in cfg["streams"]:
        if "labels" in sc:
            labels[sc["id"]] = _read_labels(sc["id"], base / sc["labels"]["path"])
    ref = cfg.get("reference")
    if ref is not None and ref not in streams:
        raise ValueError(f"reference stream '{ref}' not found among {sorted(streams)}")
    return Recording(id=cfg.get("recording", path.stem), streams=streams, reference=ref, labels=labels,
                     warnings=warnings)


def _read_labels(sid, path) -> Box2DLabels:
    t = READERS["csv"](path)
    need = ["t_ns", "track_id", "cx", "cy", "w", "h"]
    missing = [c for c in need if c not in t]
    if missing:
        raise ValueError(f"labels for '{sid}' ({path}): missing column(s) {missing}")
    n = len(t["t_ns"])
    return Box2DLabels(
        sid, np.asarray(t["t_ns"], dtype=np.int64), np.asarray(t["track_id"], dtype=np.int64),
        np.column_stack([np.asarray(t[c], dtype=float) for c in ("cx", "cy", "w", "h")]),
        np.asarray(t["source"], dtype="U12") if "source" in t else np.full(n, "gt", dtype="U12"),
        np.asarray(t["confidence"], dtype=float) if "confidence" in t else np.ones(n))
