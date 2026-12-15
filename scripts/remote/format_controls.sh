#!/usr/bin/env bash
# Format controls (configs/strand_b/format_controls) on a pod that is set up (scripts/remote/setup.sh).
#   python -m ttc_reasoning.strand_b.remote.bench_workers 4 6 8   # first: pick WORKERS (about 10 min)
#   SET=core|all WORKERS=6 bash scripts/remote/format_controls.sh
# Runs in the background; AUTO_STOP=1 stops the pod at the end (stopped pods still bill storage: pull, then terminate).
source "$(dirname "$0")/common.sh"
Q=configs/strand_b/remote/queue_format_${SET:-core}.txt
nohup setsid bash scripts/remote/run_queue.sh "$Q" "${WORKERS:-6}" > "$LOGS/queue_format.log" 2>&1 &
echo "started (pid $!)"
echo "  progress: python -m ttc_reasoning.strand_b.remote.queue_tools status $Q"
echo "  results:  python -m ttc_reasoning.strand_b.eval.format_controls"
