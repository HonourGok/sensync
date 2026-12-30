"""python fetch.py OUT : MMAUD V1 extracted files (ground truth, radar, every 2nd LiDAR sweep; --images N = every N-th picture).
Pointers from a shallow git clone, content through the Git LFS batch interface."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "avid_fusion"))
from fetch import req  # noqa: E402

URL = "https://huggingface.co/datasets/Yuan-Shenghai/MMAUD"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("--git"), ap.add_argument("--lidar", type=int, default=2), ap.add_argument("--images", type=int, default=0)
    a = ap.parse_args()
    g = a.git or f"{a.out}/_git"
    if not os.path.exists(g):
        subprocess.run(["git", "clone", "-q", "--depth", "1", URL, g], check=True, env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    r, t0 = f"{g}/V1/filesystem_format", time.time()
    for kind, step in (("ground_truth", 1), ("radar_enhance_pcl", 1), ("livox_avia", a.lidar), ("lidar_360", a.lidar), ("image", a.images)):
        if not step:
            continue
        todo = {}
        for s in sorted(os.listdir(r)):
            for f in sorted(os.listdir(f"{r}/{s}/{kind}"), key=lambda x: float(x[:-4]))[::step]:
                p = f"{s}/{kind}/{f}"
                os.makedirs(f"{a.out}/{s}/{kind}", exist_ok=True)
                raw = open(f"{r}/{p}", "rb").read()
                if not raw.startswith(b"version https://git-lfs"):
                    open(f"{a.out}/{p}", "wb").write(raw)
                    continue
                q = dict(x.split(" ", 1) for x in raw.decode().strip().split("\n"))
                if not os.path.exists(f"{a.out}/{p}"):
                    todo.setdefault((q["oid"][7:], int(q["size"])), []).append(p)

        def batch(ks):
            body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": o, "size": z} for o, z in ks]}).encode()
            h = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}
            for x in json.loads(req(f"{URL}.git/info/lfs/objects/batch", body, h))["objects"]:
                b = req(x["actions"]["download"]["href"], None, x["actions"]["download"].get("header"))
                assert len(b) == x["size"]
                for p in todo[x["oid"], x["size"]]:
                    with open(f"{a.out}/{p}.part", "wb") as f:
                        f.write(b)
                    os.replace(f"{a.out}/{p}.part", f"{a.out}/{p}")

        k = list(todo)
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(batch, [k[i:i + 50] for i in range(0, len(k), 50)]))
        print(kind, len(k), "files", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
