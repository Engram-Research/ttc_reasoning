#!/usr/bin/env bash
# 5090 blend suite: stage-ordered queue on an already set-up pod (scripts/remote/setup.sh).
#   STAGES="0 1 2 3" WORKERS=4 bash scripts/remote/blend_5090.sh
# Stage 3 reads stage-1 model.pt files, so the stages must not share one queue.
source "$(dirname "$0")/common.sh"
WORKERS=${WORKERS:-4}
for s in ${STAGES:-0 1 2 3}; do
  q=$(mktemp /tmp/blend_stage$s.XXXX.txt)
  echo "configs/strand_b/blend/stage$s.yaml" > "$q"
  echo "=== blend stage $s ($WORKERS workers) ==="
  bash scripts/remote/run_queue.sh "$q" "$WORKERS"
  rm -f "$q"
done
python -m ttc_reasoning.strand_b.eval.blend_report
