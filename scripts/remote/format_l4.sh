#!/usr/bin/env bash
# Run the L4 format-control grids behind the running 4x queue with at most MAX (8) cells training at once.
# Active cells are counted by lock files (idle queue workers hold none). A worker is added when two checks
# 30 s apart both find a free slot; no run_queue.sh here, because its clean-locks would remove live locks.
#   nohup setsid bash scripts/remote/format_l4.sh > runs/logs/format_l4_wait.log 2>&1 &
source "$(dirname "$0")/common.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
MAX=${MAX:-8}
active() { find runs/strand_b/b3_* -name .lock | wc -l; }
i=0
while [ "$i" -lt "$MAX" ]; do
  a=$(active); sleep 30; b=$(active)
  echo "$(date '+%T') active $a/$b, L4 workers started $i"
  if [ "$a" -lt "$MAX" ] && [ "$b" -lt "$MAX" ]; then
    (for c in l4_both l4_rope_formats l4_nope_formats; do
       python -m ttc_reasoning.strand_b.train.grid "configs/strand_b/format_controls/$c.yaml" || true
     done) > "$LOGS/queue_format_l4_worker$i.log" 2>&1 &
    i=$((i + 1))
    sleep 60  # start-up: the new worker must hold its lock before the next count
  fi
done
wait
