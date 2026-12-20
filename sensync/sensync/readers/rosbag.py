"""ROS1 .bag reader (pure python, via the `rosbags` package; no ROS install needed).

Reader args (manifest `reader_args`):
  topic    required, e.g. "/radar_enhanced_pcl"
  fields   {column: "dotted.path"} read from every message, e.g. {x: pose.position.x}. Default per message type:
           PointCloud/PointCloud2 -> point rows; PoseStamped/PointStamped/Odometry/PoseWithCovarianceStamped/TransformStamped -> position.
  reduce   point clouds only: "none" = one row per point (many rows share one t), "median" = one row per message
           (per-axis median of its points + n_points). Radar frames contain clutter: this is a placeholder, not a detector.
  stamp    "header" (default; falls back to bag time when a message has no header) | "bag" (time the bag recorded it)
  msgdefs  {type: path-to-.msg} to register custom types (e.g. livox_ros_driver/CustomMsg)
Time column `t_ns` is int64 nanoseconds. ROS1 header.stamp is the driver's clock; bag time is the recorder's:
they can differ (MMAUD notes most sensors have no hardware sync), which is exactly what time_align is for.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..registry import READERS


def _get(msg, dotted):
    for part in dotted.split("."):
        if not hasattr(msg, part):
            raise ValueError(f"message has no field '{part}' (path '{dotted}'); pass reader_args.fields")
        msg = getattr(msg, part)
    return msg


def _stamp_ns(msg, bag_ns, mode):
    if mode == "bag":
        return bag_ns
    h = getattr(msg, "header", None)
    if h is None:
        return bag_ns
    return int(h.stamp.sec) * 1_000_000_000 + int(h.stamp.nanosec)


_POS = {
    "PoseStamped": "pose.position", "PointStamped": "point", "Odometry": "pose.pose.position",
    "PoseWithCovarianceStamped": "pose.pose.position", "TransformStamped": "transform.translation",
}


def _default_fields(msgtype):
    base = _POS.get(msgtype.rsplit("/", 1)[-1])
    if base is None:
        raise ValueError(f"no default position fields for message type '{msgtype}'; pass reader_args.fields "
                         "{column: 'dotted.path'}")
    return {k: f"{base}.{k}" for k in "xyz"}


def _cloud2_xyz(msg):
    """sensor_msgs/PointCloud2 -> (N,3) float64 from float32 x/y/z fields (datatype 7)."""
    f = {x.name: x for x in msg.fields}
    if not all(k in f and f[k].datatype == 7 for k in "xyz"):
        raise ValueError("PointCloud2 needs float32 x, y, z fields")
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
    return np.column_stack([raw[:, f[k].offset:f[k].offset + 4].copy().view("<f4").ravel() for k in "xyz"]).astype(float)


@READERS.register("rosbag")
def rosbag_reader(path, topic=None, fields=None, reduce="none", stamp="header", msgdefs=None, **kw):
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    if not topic:
        raise ValueError("rosbag reader needs reader_args.topic")
    ts = get_typestore(Stores.ROS1_NOETIC)
    for name, mp in (msgdefs or {}).items():
        ts.register(get_types_from_msg(Path(mp).read_text(), name))
    rows, t_ns, extra = {}, [], {}
    with AnyReader([Path(path)], default_typestore=ts) as bag:
        conns = [c for c in bag.connections if c.topic == topic]
        if not conns:
            raise ValueError(f"{path}: topic '{topic}' not in bag (has: {sorted({c.topic for c in bag.connections})})")
        for conn, bag_ns, raw in bag.messages(connections=conns):
            msg = bag.deserialize(raw, conn.msgtype)
            t = _stamp_ns(msg, bag_ns, stamp)
            is_cloud = conn.msgtype.endswith(("PointCloud", "PointCloud2")) and not fields
            if is_cloud:
                pts = (_cloud2_xyz(msg) if conn.msgtype.endswith("PointCloud2")
                       else np.array([[p.x, p.y, p.z] for p in msg.points], dtype=float).reshape(-1, 3))
                if reduce == "median":
                    pts_r = np.median(pts, axis=0) if len(pts) else np.full(3, np.nan)
                    for k, v in zip("xyz", pts_r):
                        rows.setdefault(k, []).append(v)
                    extra.setdefault("n_points", []).append(len(pts))
                    t_ns.append(t)
                elif reduce == "none":
                    for k, a in zip("xyz", pts.T):
                        rows.setdefault(k, []).append(a)
                    t_ns.append(np.full(len(pts), t, np.int64))
                else:
                    raise ValueError(f"unknown reduce '{reduce}' (none | median)")
            else:
                spec = fields or _default_fields(conn.msgtype)
                for col, dotted in spec.items():
                    rows.setdefault(col, []).append(float(_get(msg, dotted)))
                t_ns.append(t)
    if not t_ns:
        raise ValueError(f"{path}: topic '{topic}' has no messages")
    cat = np.concatenate if (is_cloud and reduce == "none") else np.asarray
    out = {k: cat(v) for k, v in rows.items()}
    out.update({k: np.asarray(v) for k, v in extra.items()})
    out["t_ns"] = np.concatenate(t_ns) if isinstance(t_ns[0], np.ndarray) else np.asarray(t_ns, dtype=np.int64)
    return out
