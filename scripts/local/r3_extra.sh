#!/usr/bin/env bash
# Local M4 Pro, round 3 (5 Dec): one more grid worker beside r3_queue.sh, for configs added after it started
# (loop variants first, then the width sweep it shares with r3_queue.sh through lock files).
#   nohup caffeinate -i bash scripts/local/r3_extra.sh > runs/logs/r3_extra.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
for cfg in configs/strand_b/r3/loop_variants.yaml configs/strand_b/r3/l4_copy_rope.yaml configs/strand_b/r3/dsweep_m4.yaml; do
  echo "$(date '+%d %T') w3 start $cfg"
  $PY -m ttc_reasoning.strand_b.train.grid "$cfg" >> runs/logs/r3_w3.log 2>&1
done
echo "$(date '+%d %T') w3 done"
