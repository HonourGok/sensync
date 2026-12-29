"""Pack the code into one Kaggle notebook (no GitHub access needed). python make_notebook.py OUT.ipynb"""
import base64
import io
import json
import os
import sys
import tarfile

R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
b = io.BytesIO()
with tarfile.open(fileobj=b, mode="w:xz") as t:
    for d in ("experiments/antiuav_fusion", "experiments/robust_fusion", "sensync/sensync"):
        for p, _, fs in os.walk(f"{R}/{d}"):
            for f in sorted(fs):
                if f.endswith((".py", ".sh", "gate.json", "PROTOCOL.md")) and "__pycache__" not in p:
                    t.add(f"{p}/{f}", os.path.relpath(f"{p}/{f}", R))
code = base64.b64encode(b.getvalue()).decode()
c1 = f'''# 1) Kodu aç
import base64, io, os, tarfile
os.makedirs("/kaggle/temp/sensync", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{code}")), mode="r:xz").extractall("/kaggle/temp/sensync", filter="data")
print("kod hazir")'''
c2 = '''# 2) Kontrol: GPU, eski agirliklar ve hazir veri (veri hazirlik notebook'unun ciktisi prep.tar)
import glob, shutil, tarfile, torch
assert torch.cuda.device_count() >= 1, "Ayarlardan Accelerator: GPU T4 x2 sec"
os.makedirs("/kaggle/temp/w", exist_ok=True)
for f in ("ir.pt", "rgb.pt", "mid_aux.pt", "align_selfcal.json"):
    p = glob.glob(f"/kaggle/input/**/{f}", recursive=True)
    assert p, f"{f} yok: Add Input > Your Work > notebook68647c255e ve notebooka5b1f292c8 ekle"
    shutil.copy(p[0], "/kaggle/temp/w/" + f)
t = glob.glob("/kaggle/input/**/prep.tar", recursive=True)
assert t, "prep.tar yok: veri hazirlik notebook'unun ciktisini Add Input ile ekle"
os.makedirs("/kaggle/temp/full", exist_ok=True); os.makedirs("/kaggle/temp/smoke", exist_ok=True)
tarfile.open(t[0]).extractall("/kaggle/temp/full", filter="data")
os.symlink("/kaggle/temp/full/prep", "/kaggle/temp/smoke/prep")
print(torch.cuda.device_count(), "GPU, agirliklar ve veri hazir")'''
c3 = '''%%bash
# 3) Kisa deneme (hata varsa burada durur), sonra tam egitim
set -euo pipefail
pip install -q timm
cd /kaggle/temp/sensync/experiments/robust_fusion/learned
SMOKE=1 bash run_kaggle.sh /kaggle/temp/smoke /kaggle/temp/smoke_res /kaggle/temp/w > /kaggle/working/smoke.log 2>&1 || { tail -40 /kaggle/working/smoke.log; exit 1; }
if grep -q FAILED /kaggle/working/smoke.log || ! grep -q "ALL DONE" /kaggle/working/smoke.log; then tail -60 /kaggle/working/smoke.log; exit 1; fi
echo "deneme tamam"
# haftalik GPU kotasina sigmasi icin model basina MINUTES dakika; toplam sure asilirsa o ana kadarki ciktilar kaydedilir
MINUTES=35 STOP_AFTER=175 timeout 220m bash run_kaggle.sh /kaggle/temp/full /kaggle/working/results /kaggle/temp/w || echo "SURE DOLDU veya HATA"'''
cell = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.splitlines(True)}  # noqa: E731
nb = {"cells": [cell(c) for c in (c1, c2, c3)], "nbformat": 4, "nbformat_minor": 4,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}}
json.dump(nb, open(sys.argv[1], "w"))
print(len(code) // 1024, "KB kod")
