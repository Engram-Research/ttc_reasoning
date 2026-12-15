#!/usr/bin/env bash
# Local M4 Pro, round 3 (5 Dec). WORKERS grid workers (default 3) each walk the same config list in order; lock files
# keep two workers off one cell. Queue: L4 copy RoPE (6) -> width sweep A5 / PSL(2,7) (42), then anything listed in
# EXTRA (e.g. the looped L16 variants once their code is in).
#   nohup caffeinate -i bash scripts/local/r3_queue.sh > runs/logs/r3_queue.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
QUEUE="configs/strand_b/r3/l4_copy_rope.yaml configs/strand_b/r3/dsweep_m4.yaml ${EXTRA:-}"
mkdir -p runs/logs
worker() {
  local w=$1
  for cfg in $QUEUE; do
    echo "$(date '+%d %T') w$w start $cfg"
    $PY -m ttc_reasoning.strand_b.train.grid "$cfg" >> "runs/logs/r3_w$w.log" 2>&1
  done
  echo "$(date '+%d %T') w$w done"
}
for w in $(seq 0 $(( ${WORKERS:-3} - 1 ))); do worker "$w" & sleep 20; done
wait
echo "$(date '+%d %T') r3 queue done"
