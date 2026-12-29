#!/usr/bin/env bash
# bash run_kaggle.sh WORK RESULTS WEIGHTS   (WEIGHTS: ir.pt rgb.pt mid_aux.pt align_selfcal.json). SMOKE=1: few steps.
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; W=$1; R=$2; WT=$3; T0=$(date +%s)
mkdir -p "$W/runs" "$R"; export SENSYNC_PATH="$H/../../../sensync"
MIN=${MINUTES:-70}; LIM=""; EXTRA=""; EV=1
if [ "${SMOKE:-0}" = 1 ]; then LIM="--limit 2"; EXTRA="--max_steps 5 --n_val 8 --epochs 1"; MIN=2; EV=20; fi
if [ ! -f "$W/prep/index.json" ] && [ ! -f "$W/data/label_new/test.json" ]; then
  python -c "from huggingface_hub import snapshot_download as s; s('CornBac0n/Anti-UAV-RGBT', repo_type='dataset', local_dir='$W/data', max_workers=4)"
fi
[ -f "$W/prep/index.json" ] || python "$H/../../antiuav_fusion/prepare.py" --root "$W/data" --out "$W/prep" --workers 4 \
  --temporal --stride_train 10 --stride_val 5 --stride_test 18 $LIM 2>&1 | grep -v -i warning | tee "$R/prepare.log"
run () {  # gpu kind seed
  local N="$2_s$3"
  if [ $(( ($(date +%s) - T0) / 60 )) -gt ${STOP_AFTER:-430} ]; then echo "SKIPPED $N (time)" | tee -a "$R/skipped.txt"; return; fi
  CUDA_VISIBLE_DEVICES=$1 python "$H/train.py" --prep "$W/prep" --weights "$WT" --kind $2 --seed $3 --out "$W/runs/$N" \
    --epochs 20 --max_minutes "$MIN" $EXTRA > "$R/train_$N.log" 2>&1 || { echo "FAILED $N"; tail -5 "$R/train_$N.log"; rm -rf "$W/runs/$N"; return; }
  mkdir -p "$R/weights"; cp "$W/runs/$N/best.pt" "$R/weights/$N.pt"; cp "$W/runs/$N/log.json" "$R/log_$N.json"
  echo "$N: $(grep '^epoch' "$R/train_$N.log" | tail -1)"
}
G2=$([ "$(python -c 'import torch;print(torch.cuda.device_count())')" -ge 2 ] && echo 1 || echo 0)
( run 0 full 0; run 0 full 1; run 0 full 2; run 0 reliability 0 ) &
A=$!
[ "$G2" = 1 ] || wait $A
( run $G2 augment 0; run $G2 augment 1; run $G2 augment 2 ) &
wait
inf () { CUDA_VISIBLE_DEVICES=$1 python "$H/infer.py" --prep "$W/prep" --weights "$WT" --selfcal "$WT/align_selfcal.json" --runs "$W/runs" \
  --split $2 --every $3 --out "$R/dets" > "$R/infer_$2.log" 2>&1 || { echo "INFER FAILED $2"; tail -5 "$R/infer_$2.log"; }; }
inf 0 test $EV & [ "$G2" = 1 ] || wait
inf $G2 val $(( 4 * EV )) & wait
python "$H/report.py" "$R/dets" "$R" 2>&1 | grep -v -i warning
echo "ALL DONE $(( ($(date +%s) - T0) / 60 )) min"
