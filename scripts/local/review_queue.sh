#!/usr/bin/env bash
# Local M4 Pro, review round (30 Nov). Three grid workers; each walks the same config list in order and lock files
# keep two workers off one cell. Workers 0 and 1 take the two E3 seed-2 cells (L32, L24; ~1.5 days); worker 2 starts
# on the S4 L8 seed cells (1x, then 4x) and the E3 workers join it when they finish.
#   nohup caffeinate -i bash scripts/local/review_queue.sh > runs/logs/review_queue.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
E3=configs/strand_b/b1_depth_form_s2_local.yaml
P1=configs/strand_b/b2_seeds_p1.yaml
P4=configs/strand_b/b2_seeds_p4.yaml
mkdir -p runs/logs
worker() {
  local w=$1; shift
  for cfg in "$@"; do
    echo "$(date '+%d %T') w$w start $cfg"
    $PY -m ttc_reasoning.strand_b.train.grid "$cfg" >> "runs/logs/review_w$w.log" 2>&1
  done
  echo "$(date '+%d %T') w$w done"
}
worker 0 $E3 $P1 $P4 &
sleep 20
worker 1 $E3 $P1 $P4 &
sleep 20
worker 2 $P1 $P4 $E3 &
wait
echo "$(date '+%d %T') review queue done"
