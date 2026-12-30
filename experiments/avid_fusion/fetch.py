"""python fetch.py OUT [--step 4] : AVID frames (every STEP-th and the one before it).
Labels and file pointers come from one shallow git clone, images through the Git LFS batch interface (one request per 100 files);
asking for 96,000 files one by one runs into the public rate limit."""
import argparse
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://huggingface.co/datasets/Dharini24/AVID"


def req(url, data=None, head=None):
    for t in range(12):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, head or {}), timeout=60) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(30 if isinstance(e, urllib.error.HTTPError) and e.code == 429 else min(2 ** t, 20))
    raise err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("--step", type=int, default=4), ap.add_argument("--only", default="")
    a = ap.parse_args()
    t0, g = time.time(), f"{a.out}/_git"
    if not os.path.exists(g):
        subprocess.run(["git", "clone", "-q", "--depth", "1", URL, g], check=True, env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"})
    todo, n = {}, 0
    for s in ("train", "val"):
        for v in sorted(os.listdir(f"{g}/labels/{s}")):
            if a.only not in v:
                continue
            os.makedirs(f"{a.out}/labels/{s}/{v}", exist_ok=True)
            for l in sorted(os.listdir(f"{g}/labels/{s}/{v}"))[::a.step]:
                shutil.copy(f"{g}/labels/{s}/{v}/{l}", f"{a.out}/labels/{s}/{v}/{l}")
                n += 1
                for m in ("rgb", "ir"):
                    for i in (int(l[:-4]), int(l[:-4]) - 1):
                        p = f"images/{m}/{s}/{v}/{i:06d}.jpg"
                        if os.path.exists(f"{g}/{p}") and not os.path.exists(f"{a.out}/{p}"):
                            q = dict(x.split(" ", 1) for x in open(f"{g}/{p}").read().strip().split("\n"))
                            todo.setdefault((q["oid"][7:], int(q["size"])), []).append(p)
    print(n, "frames,", len(todo), "images to fetch", round(time.time() - t0), "s", flush=True)

    def batch(ks):
        body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": o, "size": z} for o, z in ks]}).encode()
        h = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}
        for x in json.loads(req(f"{URL}.git/info/lfs/objects/batch", body, h))["objects"]:
            d = x["actions"]["download"]
            b = req(d["href"], None, d.get("header"))
            assert len(b) == x["size"]
            for p in todo[x["oid"], x["size"]]:
                os.makedirs(os.path.dirname(f"{a.out}/{p}"), exist_ok=True)
                with open(f"{a.out}/{p}", "wb") as f:
                    f.write(b)

    k = list(todo)
    with ThreadPoolExecutor(24) as ex:
        list(ex.map(batch, [k[i:i + 100] for i in range(0, len(k), 100)]))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
