#!/usr/bin/env bash
# On the M1 (30 Nov): the not-yet-started bc6a_t4_patience4 cells moved to the RTX PRO 6000 pods. Locks them here
# so the M1 queue skips them; running cells finish normally. Refuses a cell that has already started on the M1.
set -euo pipefail
cd "${TTC_M1_DIR:-$HOME/ttc_m1}/runs/strand_b/bc6a_t4_patience4"
for c in T4_cot_echo_L8_d128_rope_k32_s2 T4_{direct,cot,cot_echo}_L8_d128_nope_k32_s{0,1,2}; do
  if [ -e "$c/metrics.jsonl" ] || [ -e "$c/final.json" ]; then echo "ALREADY STARTED HERE: $c (tell Claude)"; continue; fi
  mkdir -p "$c"; echo "moved to pod" > "$c/.lock"; echo "locked $c"
done
