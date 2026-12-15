#!/usr/bin/env bash
# Keeps 2 grid workers on the local GPU (29 Nov, 12 h window): every minute, if fewer than 2 strand_b grid processes
# run, starts one worker on the filler config. A filler worker runs the filler cells one after another (lock files
# keep two workers off the same cell) and exits when none are left.
#   nohup caffeinate -i bash scripts/local/fill_workers.sh > runs/logs/local_fill.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
FILL=configs/strand_b/b1_depth_form_local_fill.yaml
END=$(($(date +%s) + ${HOURS:-14} * 3600))
n=0
while [ "$(date +%s)" -lt "$END" ]; do
  if [ "$(pgrep -f 'ttc_reasoning.strand_b.train.grid' | wc -l)" -lt 2 ]; then
    if [ "$($PY -m ttc_reasoning.strand_b.train.grid $FILL --dry-run | head -1 | cut -d' ' -f1)" = 0 ]; then
      echo "$(date '+%d %T') filler cells all done"; break
    fi
    echo "$(date '+%d %T') worker free, starting filler worker $n"
    $PY -m ttc_reasoning.strand_b.train.grid $FILL > runs/logs/local_fill_w$n.log 2>&1 &
    n=$((n + 1))
    sleep 120
  fi
  sleep 60
done
echo "$(date '+%d %T') fill_workers done"
