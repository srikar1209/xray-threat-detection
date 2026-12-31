#!/usr/bin/env bash
# Train every arm with every seed. JOBS runs at a time.
set -u
SEEDS=${SEEDS:-"0 1 2"}; JOBS=${JOBS:-2}; THREADS=${THREADS:-1}; CONFIG=${CONFIG:-configs/cpu.yaml}
mkdir -p runs/logs
for s in $SEEDS; do for a in real physics oversample naive; do
  [ -f "runs/yolo_${a}_s${s}/info.json" ] || echo "$a $s"
done; done | xargs -P "$JOBS" -L 1 bash -c \
  'python3 -m xray_threat.train_yolo --config '"$CONFIG"' --threads '"$THREADS"' --arm $0 --seed $1 > runs/logs/yolo_$0_s$1.log 2>&1'
