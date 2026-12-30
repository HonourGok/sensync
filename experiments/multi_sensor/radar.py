"""python radar.py DATA OUT SEQ... : one radar detection per scan with the repository's own detector (sensync.detect), age-corrected times."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sensync"))
from sensync.detect import age_corrected_times, detect_scans  # noqa: E402


def load(d):
    f = sorted(os.listdir(d), key=lambda x: float(x[:-4]))
    return np.array([float(x[:-4]) for x in f]), [np.load(f"{d}/{x}").reshape(-1, 3) for x in f]


if __name__ == "__main__":
    data, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    for s in sys.argv[3:]:
        t, R = load(f"{data}/{s}/radar_enhance_pcl")
        ns = np.concatenate([np.full(len(r), int(round(x * 1e9)), np.int64) for x, r in zip(t, R)])
        td, c, n, age = detect_scans(ns, np.concatenate(R).astype(float), return_age=True, dedupe=True)
        np.savez(f"{out}/radar_{s}.npz", t=age_corrected_times(td / 1e9, age), t_raw=td / 1e9, xyz=c, n=n)
        print(s, len(t), "scans", len(td), "detections", flush=True)
