#!/usr/bin/env bash
# Round 2: RGB auxiliary target + frame t-1. Usage: bash run_v2.sh WORK RESULTS V1_RESULTS_DIR [smoke]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$1"; RES="$2"; V1="$3"; SMOKE="${4:-}"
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
  python "$HERE/prepare.py" --root "$WORK/data" --out "$WORK/prep" --workers "$W" --temporal $LIM 2>&1 | tee "$RES/prepare.log"
fi
train_one () {  # name mode gpu workers minutes extra-args
  local N=$1 M=$2 G=$3 NW=$4 MIN=$5; shift 5
  local BS=${BS_OVERRIDE:-16}; [ "$M" = "mid" ] && BS=${BS_OVERRIDE:-12}
  CUDA_VISIBLE_DEVICES=$G python "$HERE/train.py" --data "$WORK/prep" --mode $M --out "$WORK/runs/$N" --epochs $EP \
    --bs $BS --workers $NW --max_minutes $MIN $STEPS $VAL "$@" > "$RES/train_$N.log" 2>&1 || echo "TRAIN FAILED $N" >> "$RES/train_$N.log"
  cp "$WORK/runs/$N/train_log.json" "$RES/train_log_$N.json" 2>/dev/null || true
  echo "== $N"; grep -E "^epoch|budget|FAILED|Error" "$RES/train_$N.log" | tail -12
}
HW=$(( (W + 1) / 2 ))
if [ "$NGPU" -ge 2 ]; then
  ( train_one ir_t ir 0 $HW ${MIN_IRT:-50} --temporal; train_one mid_aux mid 0 $HW ${MIN_A:-95} --aux ) &
  ( train_one mid_t mid 1 $HW ${MIN_T:-95} --temporal; train_one mid_aux_t mid 1 $HW ${MIN_AT:-100} --temporal --aux ) &
  wait
else
  train_one ir_t ir 0 $W 50 --temporal; train_one mid_aux mid 0 $W 60 --aux
  train_one mid_t mid 0 $W 60 --temporal; train_one mid_aux_t mid 0 $W 60 --temporal --aux
fi
CUDA_VISIBLE_DEVICES=0 python "$HERE/infer_v2.py" --data "$WORK/prep" --runs "$WORK/runs" --v1 "$V1" --out "$RES" \
  --workers "$W" $TEST 2>&1 | grep -vE "Warning|return q" | tee "$RES/infer_v2.log"
mkdir -p "$RES/weights"; for N in ir_t mid_aux mid_t mid_aux_t; do cp "$WORK/runs/$N/best.pt" "$RES/weights/$N.pt" 2>/dev/null || true; done
echo "ALL DONE"; cat "$RES/results_v2.md"
