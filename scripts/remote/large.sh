#!/usr/bin/env bash
# Large pod (RTX PRO 6000 96 GB): Tier P / Tier M, one worker (each cell fills the GPU). Detached from SSH.
#   bash scripts/remote/large.sh [QUEUE]    default queue_large.txt (single pod); two pods: queue_large_a.txt / _b.txt
#   then: tail -f runs/logs/queue_large*_worker0.log
source "$(dirname "$0")/common.sh"
QUEUE=${1:-configs/strand_b/remote/queue_large.txt}; tag=$(basename "$QUEUE" .txt)
nohup setsid bash scripts/remote/run_queue.sh "$QUEUE" 1 > "$LOGS/$tag.log" 2>&1 &
echo "started (pid $!); logs in $LOGS/${tag}_*.log; status: python -m ttc_reasoning.strand_b.remote.queue_tools status $QUEUE"
