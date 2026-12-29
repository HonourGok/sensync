"""Notebook that finishes the test faults left over from the training run. python make_test_notebook.py OUT.ipynb
GPU session: the two remaining seen faults, one per GPU. CPU session: one unseen fault, chosen by PART (1-4)."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, f"{HERE}/make_notebook.py", sys.argv[1]], check=True)
nb = json.load(open(sys.argv[1]))
RUN = r'''# Yarim kalan test durumlari. GPU'da: rgb_freeze + rgb_shift. CPU'da: asagidaki PART (1-4) ile secilen tek durum.
PART = 1
import glob, os, shutil, subprocess, sys, tarfile, torch
UNSEEN = ["ir_lowcontrast", "ir_stripe", "rgb_fog", "rgb_motion"]
gpus = torch.cuda.device_count()
todo = ["rgb_freeze", "rgb_shift"] if gpus else [UNSEEN[PART - 1]]
print("durumlar:", todo, "| GPU:", gpus, flush=True)
I, T, O = os.environ.get("SS_IN", "/kaggle/input"), os.environ.get("SS_TMP", "/kaggle/temp"), os.environ.get("SS_OUT", "/kaggle/working")
one = lambda pat: (sorted(glob.glob(f"{I}/**/{pat}", recursive=True)) or [None])[0]
os.makedirs(f"{T}/w", exist_ok=True)
for f in ("ir.pt", "rgb.pt", "mid_aux.pt", "align_selfcal.json"):
    p = one(f); assert p, f + " yok"; shutil.copy(p, f"{T}/w/{f}")
names = ["full_s0", "full_s1", "full_s2", "augment_s0", "augment_s1", "augment_s2", "reliability_s0"]
for n in names:
    p = one(f"results/weights/{n}.pt"); assert p, n + " yok: egitim notebook'unun ciktisini ekle"
    os.makedirs(f"{T}/runs/{n}", exist_ok=True); shutil.copy(p, f"{T}/runs/{n}/best.pt")
if not os.path.exists(f"{T}/prep/index.json"):
    t = one("prep.tar"); assert t, "prep.tar yok"; tarfile.open(t).extractall(T, filter="data")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
L = f"{T}/sensync/experiments/robust_fusion/learned"
P = []
for i, f in enumerate(todo):
    env = dict(os.environ, SENSYNC_PATH=f"{T}/sensync/sensync", CUDA_VISIBLE_DEVICES=str(i % gpus) if gpus else "")
    P.append(subprocess.Popen([sys.executable, f"{L}/infer.py", "--prep", f"{T}/prep", "--weights", f"{T}/w", "--selfcal", f"{T}/w/align_selfcal.json",
                               "--runs", f"{T}/runs", "--split", "test", "--every", os.environ.get("SS_EVERY", "1"), "--faults", f, "--out", f"{O}/dets"], env=env))
bad = [p.wait() for p in P]
print("cikis kodlari", bad, os.listdir(f"{O}/dets"))
assert not any(bad)
print("TEST TAMAM", todo)'''
nb["cells"] = [nb["cells"][0], dict(nb["cells"][1], source=RUN.splitlines(True))]
nb["metadata"]["kaggle"] = {"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False}
json.dump(nb, open(sys.argv[1], "w"))
