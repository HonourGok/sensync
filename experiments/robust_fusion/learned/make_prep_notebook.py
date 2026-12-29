"""Data preparation notebook for Kaggle, CPU only, so no GPU quota is spent on downloads. python make_prep_notebook.py OUT.ipynb"""
import json
import sys

SRC = r'''%%bash
# SenSync veri hazirligi (GPU gerekmez, Accelerator: None). Cikti: /kaggle/working/prep.tar
set -euo pipefail
mkdir -p /kaggle/temp && cd /kaggle/temp
pip install -q huggingface_hub
git clone -q https://github.com/HonourGok/sensync
git -C sensync checkout -q 805b83208cac248db93e471833acb0f729099c9e
ok=0
for i in $(seq 1 30); do
  if python -c "from huggingface_hub import snapshot_download as s; s('CornBac0n/Anti-UAV-RGBT', repo_type='dataset', local_dir='data', max_workers=2)" > dl.log 2>&1; then ok=1; break; fi
  echo "indirme denemesi $i kesildi: $(tail -1 dl.log | cut -c1-200)"; sleep 90
done
[ "$ok" = 1 ] || { echo "INDIRME BASARISIZ"; exit 1; }
echo "indirme tamam"; du -sh data
export SENSYNC_PATH=/kaggle/temp/sensync/sensync
python sensync/experiments/antiuav_fusion/prepare.py --root data --out prep --workers 4 --temporal --stride_train 10 --stride_val 5 --stride_test 18
du -sh prep
tar cf /kaggle/working/prep.tar prep
ls -la /kaggle/working
echo "HAZIRLIK TAMAM"'''
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": SRC.splitlines(True)}],
      "nbformat": 4, "nbformat_minor": 4,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False}}}
json.dump(nb, open(sys.argv[1], "w"))
