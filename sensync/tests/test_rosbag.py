import numpy as np
import pytest

pytest.importorskip("rosbags")
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

import sensync  # noqa: F401
from sensync.registry import READERS


def _make_bag(path):
    ts = get_typestore(Stores.ROS1_NOETIC)
    T = ts.types
    with Writer(path) as w:
        c_pc = w.add_connection("/radar_pcl", "sensor_msgs/msg/PointCloud", typestore=ts)
        c_gt = w.add_connection("/leica/pose", "geometry_msgs/msg/PoseStamped", typestore=ts)
        for i in range(10):
            t = 1_700_000_000_000_000_000 + i * 66_666_667
            hdr = T["std_msgs/msg/Header"](seq=i, stamp=T["builtin_interfaces/msg/Time"](sec=t // 10**9, nanosec=t % 10**9), frame_id="r")
            pts = [T["geometry_msgs/msg/Point32"](x=float(i + k), y=2.0, z=30.0 + k) for k in range(3)]
            w.write(c_pc, t + 5_000_000, ts.serialize_ros1(T["sensor_msgs/msg/PointCloud"](header=hdr, points=pts, channels=[]), "sensor_msgs/msg/PointCloud"))
            if i % 3 == 0:
                pose = T["geometry_msgs/msg/Pose"](position=T["geometry_msgs/msg/Point"](x=float(i), y=1.0, z=2.0),
                                                    orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0))
                w.write(c_gt, t, ts.serialize_ros1(T["geometry_msgs/msg/PoseStamped"](header=hdr, pose=pose), "geometry_msgs/msg/PoseStamped"))


def test_rosbag_reader_points_median_and_pose(tmp_path):
    p = tmp_path / "a.bag"
    _make_bag(p)
    r = READERS["rosbag"](str(p), topic="/radar_pcl", reduce="none")
    assert len(r["t_ns"]) == 30 and r["t_ns"].dtype == np.int64
    m = READERS["rosbag"](str(p), topic="/radar_pcl", reduce="median")
    assert len(m["t_ns"]) == 10 and m["n_points"][0] == 3 and m["z"][0] == 31.0
    g = READERS["rosbag"](str(p), topic="/leica/pose")
    assert len(g["t_ns"]) == 4 and g["x"].tolist() == [0.0, 3.0, 6.0, 9.0]
    b = READERS["rosbag"](str(p), topic="/radar_pcl", reduce="median", stamp="bag")
    assert (b["t_ns"] - m["t_ns"] == 5_000_000).all()  # bag time != header stamp: kept distinguishable
    with pytest.raises(ValueError, match="not in bag"):
        READERS["rosbag"](str(p), topic="/nope")
