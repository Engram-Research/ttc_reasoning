#!/usr/bin/env bash
# Local M4 Pro, round 3 (6 Dec): S4 width check (configs/strand_b/r3/dsweep_s4_m4.yaml, 21 small cells) once everything
# else on this machine is done: waits for the width-sweep queue and both loop workers to finish, then 3 workers.
#   nohup caffeinate -i bash scripts/local/r3_s4.sh > runs/logs/r3_s4.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export PYTHONUNBUFFERED=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
until /usr/bin/grep -q "r3 queue done" runs/logs/r3_queue.log && /usr/bin/grep -q "w3 done" runs/logs/r3_extra.log \
      && /usr/bin/grep -q "w4 done" runs/logs/r3_loop2.log; do sleep 120; done
echo "$(date '+%d %T') start S4 width check"
for w in 5 6 7; do $PY -m ttc_reasoning.strand_b.train.grid configs/strand_b/r3/dsweep_s4_m4.yaml >> runs/logs/r3_w$w.log 2>&1 & sleep 20; done
wait
echo "$(date '+%d %T') S4 width check done"
