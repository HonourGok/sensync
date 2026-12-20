#!/usr/bin/env bash
# Full Anti-UAV RGB-T fusion experiment. Usage: bash run_all.sh WORK_DIR RESULT_DIR [smoke]
# Two GPUs: stream A (GPU0) ir -> rgbw -> early, stream B (GPU1) rgb -> mid. One GPU: everything on GPU0.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$1"; RES="$2"; SMOKE="${3:-}"
mkdir -p "$WORK" "$RES"
export SENSYNC_PATH="$HERE/../../sensync"
EP=${EPOCHS:-10}; LIM=""; STEPS=""; VAL=""; TEST=""
if [ "$SMOKE" = "smoke" ]; then EP=1; LIM="--limit 2"; STEPS="--max_steps 3"; VAL="--max_val 16"; TEST="--max_test 2 --test_every 6"; fi
W=${WORKERS:-4}
NGPU=$(python -c "import torch;print(torch.cuda.device_count())")

if [ ! -f "$WORK/data/label_new/test.json" ]; then
  python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("CornBac0n/Anti-UAV-RGBT", repo_type="dataset", local_dir="$WORK/data", max_workers=8)
PY
fi
if [ ! -f "$WORK/prep/index.json" ]; then
  python "$HERE/prepare.py" --root "$WORK/data" --out "$WORK/prep" --workers "$W" $LIM 2>&1 | tee "$RES/prepare.log"
fi
cp "$WORK/prep/align_label.json" "$RES/" || true

train_one () {  # mode gpu workers minutes
  local M=$1 G=$2 NW=$3 MIN=$4
  if [ -f "$WORK/runs/$M/best.pt" ] && [ "$SMOKE" != "smoke" ]; then return; fi
  local BS=${BS_OVERRIDE:-16}; [ "$M" = "mid" ] && BS=${BS_OVERRIDE:-12}
  CUDA_VISIBLE_DEVICES=$G python "$HERE/train.py" --data "$WORK/prep" --mode $M --out "$WORK/runs/$M" --epochs $EP \
    --bs $BS --workers $NW --max_minutes $MIN $STEPS $VAL > "$RES/train_$M.log" 2>&1 || echo "TRAIN FAILED $M" >> "$RES/train_$M.log"
  cp "$WORK/runs/$M/train_log.json" "$RES/train_log_$M.json" 2>/dev/null || true
  grep -E "^epoch|budget|FAILED|Error" "$RES/train_$M.log" | tail -15
}
if [ "$NGPU" -ge 2 ]; then
  HW=$(( (W + 1) / 2 ))
  ( train_one ir 0 $HW ${MIN_IR:-55}; train_one rgbw 0 $HW ${MIN_RGBW:-55}; train_one early 0 $HW ${MIN_EARLY:-60} ) &
  ( train_one rgb 1 $HW ${MIN_RGB:-75}; train_one mid 1 $HW ${MIN_MID:-100} ) &
  wait
else
  for M in ir rgb rgbw early mid; do train_one $M 0 $W 60; done
fi
CUDA_VISIBLE_DEVICES=0 python "$HERE/infer.py" --data "$WORK/prep" --runs "$WORK/runs" --out "$RES" --workers "$W" $TEST 2>&1 | grep -vE "Warning|return q" | tee "$RES/infer.log"
mkdir -p "$RES/weights"; for M in ir rgb rgbw early mid; do cp "$WORK/runs/$M/best.pt" "$RES/weights/$M.pt" 2>/dev/null || true; done
echo "ALL DONE"
