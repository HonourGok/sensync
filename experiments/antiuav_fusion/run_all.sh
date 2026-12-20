#!/usr/bin/env bash
# Full Anti-UAV RGB-T fusion experiment. Usage: bash run_all.sh WORK_DIR RESULT_DIR [smoke]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$1"; RES="$2"; SMOKE="${3:-}"
mkdir -p "$WORK" "$RES"
export SENSYNC_PATH="$HERE/../../sensync"
EP=12; LIM=""; STEPS=""; VAL=""; TEST=""
if [ "$SMOKE" = "smoke" ]; then EP=1; LIM="--limit 2"; STEPS="--max_steps 3"; VAL="--max_val 16"; TEST="--max_test 2 --test_every 6"; fi
W=${WORKERS:-4}

if [ ! -f "$WORK/data/label_new/test.json" ]; then
  python - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("CornBac0n/Anti-UAV-RGBT", repo_type="dataset", local_dir="$WORK/data", max_workers=8)
EOF
fi
if [ ! -f "$WORK/prep/index.json" ]; then
  python "$HERE/prepare.py" --root "$WORK/data" --out "$WORK/prep" --workers "$W" $LIM 2>&1 | tee "$RES/prepare.log"
fi
cp "$WORK/prep/align_label.json" "$RES/" || true
for M in ir rgb rgbw early mid; do
  if [ ! -f "$WORK/runs/$M/best.pt" ] || [ "$SMOKE" = "smoke" ]; then
    BS=${BS_OVERRIDE:-16}; [ "$M" = "mid" ] && BS=${BS_OVERRIDE:-12}
    python "$HERE/train.py" --data "$WORK/prep" --mode $M --out "$WORK/runs/$M" --epochs $EP --bs $BS \
      --workers "$W" $STEPS $VAL 2>&1 | tee "$RES/train_$M.log"
    cp "$WORK/runs/$M/train_log.json" "$RES/train_log_$M.json"
  fi
done
python "$HERE/infer.py" --data "$WORK/prep" --runs "$WORK/runs" --out "$RES" --workers "$W" $TEST 2>&1 | tee "$RES/infer.log"
mkdir -p "$RES/weights"; for M in ir rgb rgbw early mid; do cp "$WORK/runs/$M/best.pt" "$RES/weights/$M.pt" 2>/dev/null || true; done
echo "ALL DONE"
