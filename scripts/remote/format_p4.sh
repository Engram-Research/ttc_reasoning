#!/usr/bin/env bash
# Run the 4x-patience queue behind the core queue with at most 8 workers on the GPU (8 workers use ~23 of 32 GB):
# 5 workers start when the core queue has at most 3 cells left, 3 more when it is empty.
#   nohup setsid bash scripts/remote/format_p4.sh > runs/logs/format_p4_wait.log 2>&1 &
source "$(dirname "$0")/common.sh"
QT="python -m ttc_reasoning.strand_b.remote.queue_tools"
CORE=configs/strand_b/remote/queue_format_core.txt
wait_core() {  # until at most $1 core cells are unfinished
  local todo running
  while true; do
    read -r todo running < <($QT remaining "$CORE")
    echo "$(date '+%T') core: $todo unfinished, $running running"
    [ "$todo" -le "$1" ] && break
    sleep 30
  done
}
wait_core 3
bash scripts/remote/run_queue.sh configs/strand_b/remote/queue_format_p4.txt 5 &
wait_core 0
# plain grid workers: a second run_queue.sh would remove the live locks of the first
for i in 5 6 7; do
  (for c in p4_both p4_formats; do python -m ttc_reasoning.strand_b.train.grid "configs/strand_b/format_controls/$c.yaml" || true; done) \
    > "$LOGS/queue_format_p4_worker$i.log" 2>&1 &
  sleep 20
done
wait
