"""Writers: the canonical recording (itself a valid manifest), MOT and COCO label files."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from .registry import STAGES
from .schema import Box2DLabels, FrameStream, Recording, TrackStream


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_labels_csv(lab: Box2DLabels, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ns", "track_id", "cx", "cy", "w", "h", "source", "confidence"])
        for i in range(len(lab)):
            w.writerow([int(lab.t_ns[i]), int(lab.track_id[i]), *[f"{v:.6f}" for v in lab.xywh[i]],
                        str(lab.source[i]), f"{lab.confidence[i]:.6f}"])


def write_canonical(rec: Recording, outdir) -> Path:
    """Track streams become npz files; raw streams (events, frames) stay where they are and are referenced.
    Recorded timestamps are never rewritten: the clock offset and the pose are stored next to them."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for sid, s in rec.streams.items():
        cfg: dict = {"id": sid, "driver": s.driver}
        if isinstance(s, TrackStream):
            table, cols = {"t_ns": s.t_ns}, {"t": "t_ns"}
            if "uv" in s.data:
                table.update(u=s.data["uv"][:, 0], v=s.data["uv"][:, 1])
                cols.update(u="u", v="v")
            if "wh" in s.data:
                table.update(w=s.data["wh"][:, 0], h=s.data["wh"][:, 1])
                cols.update(w="w", h="h")
            if "xyz" in s.data:
                table.update(x=s.data["xyz"][:, 0], y=s.data["xyz"][:, 1], z=s.data["xyz"][:, 2])
                cols.update(x="x", y="y", z="z")
            np.savez(out / f"{sid}.npz", **table)
            cfg.update(reader="npz", path=f"{sid}.npz", time_unit="ns", columns=cols)
        else:
            src = s.meta.get("source_cfg")
            if src is None:
                raise ValueError(f"stream '{sid}' ({s.kind}) has no recorded source; cannot reference its raw data")
            cfg.update({k: v for k, v in src.items() if k not in ("id", "labels", "clock_offset_s", "pose")})
        if s.intrinsics is not None and s.meta.get("intrinsics_known", True):
            cfg["intrinsics"] = s.intrinsics.to_dict()
        if s.pose is not None:
            cfg["pose"] = s.pose.to_dict()
        if s.clock.applied:
            cfg["clock_offset_s"] = float(s.clock.offset_s)
            if s.clock.drift:
                cfg["clock_drift_ppm"] = float(s.clock.drift * 1e6); cfg["clock_t_ref_ns"] = int(s.clock.t_ref_ns)
        if sid in rec.labels and len(rec.labels[sid]):
            write_labels_csv(rec.labels[sid], out / f"labels_{sid}.csv")
            cfg["labels"] = {"path": f"labels_{sid}.csv"}
        entries.append(cfg)
    manifest = {"recording": rec.id, "streams": entries}
    if rec.reference:
        manifest["reference"] = rec.reference
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    (out / "report.json").write_text(json.dumps({"report": rec.report, "warnings": rec.warnings},
                                                default=_jsonable, indent=1))
    return out / "manifest.yaml"


def nearest_frame(stream, t_ns):
    """Index of the stream sample closest in time to each label time, and whether it is within half a sample period.

    Labels whose time has no frame nearby (e.g. a label after the last frame, a CSV on another clock) are NOT
    attached to a neighbour: callers drop them and count them.
    """
    t = stream.t_ns
    j = np.clip(np.searchsorted(t, t_ns), 1, len(t) - 1) if len(t) > 1 else np.zeros(len(t_ns), int)
    if len(t) > 1:
        j = np.where(np.abs(t[j - 1] - t_ns) <= np.abs(t[j] - t_ns), j - 1, j)
        tol = 0.5 * float(np.median(np.diff(t)))
    else:
        tol = 0.0
    return j, np.abs(t[j] - t_ns) <= max(tol, 1)


def export_mot(lab: Box2DLabels, stream, path, min_confidence=0.0):
    """MOT challenge text: frame (1-based index into the stream), id, left, top, w, h, conf, -1, -1, -1."""
    j, near = nearest_frame(stream, lab.t_ns)
    frame = j + 1
    with open(path, "w") as f:
        for i in np.argsort(frame, kind="stable"):
            if lab.confidence[i] < min_confidence or not near[i]:
                continue
            cx, cy, w, h = lab.xywh[i]
            f.write(f"{frame[i]},{lab.track_id[i]},{cx - w / 2:.3f},{cy - h / 2:.3f},{w:.3f},{h:.3f},"
                    f"{lab.confidence[i]:.3f},-1,-1,-1\n")


def export_coco(lab: Box2DLabels, stream, path, min_confidence=0.0):
    """COCO detection json (bbox = [left, top, w, h]); source and track id kept as extra fields."""
    W, H = (stream.intrinsics.width, stream.intrinsics.height) if stream.intrinsics else (0, 0)
    frame, near = nearest_frame(stream, lab.t_ns)
    lab, frame = lab.select(near), frame[near]
    used = sorted(set(frame.tolist()))
    images = [{"id": int(i) + 1, "width": int(W), "height": int(H), "t_ns": int(stream.t_ns[i]),
               "file_name": Path(stream.paths[i]).name if isinstance(stream, FrameStream) else f"{stream.id}_{i:06d}"}
              for i in used]
    anns = []
    for i in range(len(lab)):
        if lab.confidence[i] < min_confidence:
            continue
        cx, cy, w, h = lab.xywh[i]
        anns.append({"id": len(anns) + 1, "image_id": int(frame[i]) + 1, "category_id": 1,
                     "bbox": [float(cx - w / 2), float(cy - h / 2), float(w), float(h)], "area": float(w * h),
                     "iscrowd": 0, "track_id": int(lab.track_id[i]), "source": str(lab.source[i]),
                     "score": float(lab.confidence[i])})
    Path(path).write_text(json.dumps({"images": images, "annotations": anns,
                                      "categories": [{"id": 1, "name": "target"}]}))


def split_of(recording_id: str, val=0.15, test=0.15) -> str:
    """Deterministic split by RECORDING (never by frame: neighbouring frames of one flight are near-duplicates)."""
    import hashlib
    x = int(hashlib.sha256(recording_id.encode()).hexdigest(), 16) % 10000 / 10000.0
    return "test" if x < test else "val" if x < test + val else "train"


def export_index(rec: Recording, path, min_confidence=0.0, val=0.15, test=0.15):
    """JSONL training index: one row per labelled sample of every stream, on the aligned clock.

    eval_ok is true only for source == 'gt': filled/tracked/transferred/consensus boxes may train a model but
    must not be what it is scored on.
    """
    with open(path, "w") as f:
        for sid, lab in rec.labels.items():
            S = rec.streams[sid]
            idx, near = nearest_frame(S, lab.t_ns)
            for j in np.argsort(lab.t_ns, kind="stable"):
                if lab.confidence[j] < min_confidence or not near[j]:
                    continue
                i = int(idx[j])
                row = {"recording": rec.id, "stream": sid, "i": i, "t_aligned_ns": int(S.clock.align_ns(lab.t_ns[j:j + 1])[0]), "clock": S.clock.status,
                       "file": Path(S.paths[i]).name if isinstance(S, FrameStream) else None,
                       "track_id": int(lab.track_id[j]), "xywh": [round(float(v), 3) for v in lab.xywh[j]],
                       "source": str(lab.source[j]), "confidence": round(float(lab.confidence[j]), 4),
                       "eval_ok": bool(lab.source[j] == "gt"), "split": split_of(rec.id, val, test)}
                f.write(json.dumps(row) + "\n")


@STAGES.register("export")
class ExportStage:
    """format: canonical | mot | coco | index (training index, see export_index). mot/coco write one file per labelled stream into `out`."""

    def __init__(self, format="canonical", out="out", min_confidence=0.0, val=0.15, test=0.15):
        self.format, self.out, self.min_confidence = format, out, min_confidence
        self.val, self.test = val, test

    def run(self, rec: Recording) -> Recording:
        out = Path(self.out)
        if self.format == "canonical":
            write_canonical(rec, out)
        elif self.format == "index":
            out.mkdir(parents=True, exist_ok=True)
            export_index(rec, out / "index.jsonl", self.min_confidence, self.val, self.test)
        elif self.format in ("mot", "coco"):
            out.mkdir(parents=True, exist_ok=True)
            for sid, lab in rec.labels.items():
                fn, ext = (export_mot, "txt") if self.format == "mot" else (export_coco, "json")
                fn(lab, rec.streams[sid], out / f"{sid}.{ext}", self.min_confidence)
        else:
            raise ValueError(f"unknown export format '{self.format}' (canonical | mot | coco | index)")
        return rec
