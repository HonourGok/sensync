#!/bin/bash
# bash run_kaggle.sh WORK OUT MINUTES : every model on every fold, two GPUs side by side. Finished runs are skipped.
set -u
W=$1; O=$2; M=${3:-12}; cd "$(dirname "$0")"; mkdir -p "$O"
python fetch.py "$W" --step 4 || exit 1
python -c "import timm; timm.create_model('resnet18', pretrained=True)" || exit 1      # download once, not in two processes
i=0
for k in any rgb ir concat any_notransplant; do for f in 0 1 2 3; do echo "$((i % 2)) $k $f"; i=$((i + 1)); done; done > "$O/jobs.txt"
for g in 0 1; do (grep "^$g " "$O/jobs.txt" | while read -r _ k f; do
  [ -f "$O/${k}_f${f}_s0.json" ] || CUDA_VISIBLE_DEVICES=$g python -W ignore train.py --root "$W" --fold "$f" --kind "$k" --minutes "$M" \
    --step 1 --bs 32 --workers 2 --test_step 2 --out "$O" > "$O/${k}_f${f}.log" 2>&1 || echo "FAILED $k $f"
  tail -1 "$O/${k}_f${f}.log"; done) & done; wait
python evaluate.py "$O" | tee "$O/results.md"
echo "BITTI $(ls "$O"/*_s0.json | wc -l)/20"
