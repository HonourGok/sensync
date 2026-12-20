"""Readers know *file formats* only. They return a table: dict[column_name -> 1-D numpy array]."""
from __future__ import annotations

import csv

import numpy as np

from ..registry import READERS


@READERS.register("npz")
def npz_reader(path, **kw):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _column(values):
    """All-integer columns stay int64 (nanosecond timestamps do not survive float64); empty cells -> NaN."""
    stripped = [v.strip() for v in values]
    empty = [v == "" for v in stripped]
    if not any(empty):
        try:
            return np.array([int(v) for v in stripped], dtype=np.int64)
        except ValueError:
            pass
    try:
        return np.array([np.nan if e else float(v) for v, e in zip(stripped, empty)], dtype=float)
    except ValueError:
        return np.array(values, dtype=object)


@READERS.register("csv")
def csv_reader(path, delimiter=",", **kw):
    """Header names are kept verbatim (stripped), so manifest `columns` can use the exact header text."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter=delimiter))
    if not rows:
        raise ValueError(f"{path}: empty file")
    header = [h.strip() for h in rows[0]]
    body = [r for r in rows[1:] if any(c.strip() for c in r)]
    for i, r in enumerate(body):
        if len(r) != len(header):
            raise ValueError(f"{path}: row {i + 2} has {len(r)} fields, header has {len(header)}")
    return {h: _column([r[j] for r in body]) for j, h in enumerate(header)}


from . import rosbag as _rosbag  # noqa: E402,F401  (registers "rosbag")


@READERS.register("image_folder")
def image_folder_reader(path, glob="*", time_from_stem=False, rate_hz=None, **kw):
    """Frames in a folder -> {'path', 't'}. Time: numeric file stems (time_from_stem) or index / rate_hz seconds.
    The unit of 't' is then declared in the manifest via time_unit."""
    from pathlib import Path

    files = sorted(Path(path).glob(glob), key=lambda q: (len(q.stem), q.stem))
    files = [q for q in files if q.is_file()]
    if not files:
        raise ValueError(f"{path}: no files match '{glob}'")
    if time_from_stem:
        try:
            t = np.array([float(q.stem) if "." in q.stem else int(q.stem) for q in files])
        except ValueError:
            raise ValueError(f"{path}: file stems are not numeric; cannot use time_from_stem") from None
    elif rate_hz:
        t = np.arange(len(files)) / float(rate_hz)
    else:
        raise ValueError("image_folder needs time_from_stem: true or rate_hz")
    return {"path": np.array([str(q) for q in files], dtype=object), "t": t}


@READERS.register("npy_folder")
def npy_folder_reader(path, glob="*.npy", columns=("x", "y", "z"), **kw):
    """One .npy per time stamp (stem = Unix seconds with decimals, e.g. 1692846887.846020.npy), as in MMAUD's
    filesystem_format. A file holding (N, k) rows becomes N rows sharing that file's time (a scan); a vector (k,)
    becomes one row. Files are opened with allow_pickle=False (downloaded data is untrusted): an object array raises.
    Returns {'t_ns' (int64, exact: parsed from the decimal text, not through float), columns...}."""
    from pathlib import Path

    files = [q for q in Path(path).glob(glob) if q.is_file()]
    if not files:
        raise ValueError(f"{path}: no files match '{glob}'")

    def stem_ns(q):
        sec, _, frac = q.stem.partition(".")
        if not sec.isdigit() or (frac and not frac.isdigit()):
            raise ValueError(f"{q}: file stem is not 'seconds[.fraction]'")
        return int(sec) * 1_000_000_000 + int((frac + "000000000")[:9])

    keyed = sorted((stem_ns(q), q) for q in files)
    ts, rows = [], []
    for t, q in keyed:
        a = np.load(q, allow_pickle=False)
        a = a.reshape(1, -1) if a.ndim == 1 else a
        if a.ndim != 2 or a.shape[1] != len(columns):
            raise ValueError(f"{q}: shape {a.shape}, expected (N, {len(columns)}) or ({len(columns)},)")
        ts.append(np.full(len(a), t, np.int64)); rows.append(a)
    A = np.concatenate(rows)
    out = {"t_ns": np.concatenate(ts)}
    out.update({c: A[:, i].astype(float) for i, c in enumerate(columns)})
    return out
