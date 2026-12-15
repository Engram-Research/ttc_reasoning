#!/usr/bin/env bash
# M4 Pro, review round add-on (1 Dec): two extra workers next to review_queue.sh.
#   w3: E3 L24 seed 3 (b1_depth_form_s3_local.yaml)
#   w4: d64 head splits moved over from the M1 (resume from the M1 checkpoints), then helps with L24 s3 / S4 4x
set -uo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs/logs
run() { uv run python -m ttc_reasoning.strand_b.train.grid "$1" >> "runs/logs/review_w$2.log" 2>&1 || true; }
( run configs/strand_b/b1_depth_form_s3_local.yaml 3 ) &
sleep 10
( run configs/strand_b/m1/b2_d64_heads.yaml 4; run configs/strand_b/b2_seeds_p4.yaml 4 ) &
wait
