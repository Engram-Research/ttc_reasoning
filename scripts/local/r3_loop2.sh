#!/usr/bin/env bash
# Local M4 Pro, round 3 (6 Dec): a second worker for the looped L16 variants (beside r3_extra.sh's), so at most two
# loop cells run at once. Waits until the first r3_queue.sh worker has finished the width sweep (no cells left to
# claim), then walks loop_variants.yaml; lock files keep it off the cell the other loop worker holds.
#   nohup caffeinate -i bash scripts/local/r3_loop2.sh > runs/logs/r3_loop2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export PYTHONUNBUFFERED=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
until /usr/bin/grep -q " w[0-9] done" runs/logs/r3_queue.log; do sleep 60; done
echo "$(date '+%d %T') w4 start configs/strand_b/r3/loop_variants.yaml"
$PY -m ttc_reasoning.strand_b.train.grid configs/strand_b/r3/loop_variants.yaml >> runs/logs/r3_w4.log 2>&1
echo "$(date '+%d %T') w4 done"
