#!/usr/bin/env bash
# Small pod (RTX 4090): Tier X, fp32, WORKERS concurrent cells (small models leave the GPU idle otherwise).
#   WORKERS=4 bash scripts/remote/small.sh  then: tail -f runs/logs/queue_small_worker*.log
source "$(dirname "$0")/common.sh"
nohup setsid bash scripts/remote/run_queue.sh configs/strand_b/remote/queue_small.txt "${WORKERS:-4}" > "$LOGS/queue_small.log" 2>&1 &
echo "started (pid $!); logs in $LOGS/queue_small_*.log; status: python -m ttc_reasoning.strand_b.remote.queue_tools status configs/strand_b/remote/queue_small.txt"
