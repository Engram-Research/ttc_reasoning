#!/usr/bin/env bash
# Local M4 Pro, round 3 (6 Dec): T6 step-rule pilot 2 (pilot 1 failed at 15:10), then (only if it passes) the 21-cell T6 grid.
#  1. Pilot (configs/strand_b/r3/t6_short_pilot.yaml, 1 cell) starts as soon as fewer than 3 grid workers run.
#  2. Pass rule (the parsing check of bc6c_t6, fixed before the pilot): final greedy accuracy at k = 1 and k = 2
#     >= 0.99 on both A5 and PSL27. Fail -> log the numbers and stop (no grid).
#  3. Pass -> wait for the S4 width check (r3_s4.sh) to finish, then 3 workers on configs/strand_b/r3/t6_short.yaml
#     (the pilot cell is part of that grid and is skipped since it has a final.json).
#   nohup caffeinate -i bash scripts/local/r3_t6.sh > runs/logs/r3_t6.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export PYTHONUNBUFFERED=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
PILOT=runs/strand_b/b3_t6_short/T6_cot_L8_d128_rope_k32_sh0.25k2_min20000_s0/final.json
while [ "$(pgrep -f 'strand_b[.]train[.]grid' | wc -l | tr -d ' ')" -ge 3 ]; do sleep 120; done
echo "$(date '+%d %T') pilot start"
$PY -m ttc_reasoning.strand_b.train.grid configs/strand_b/r3/t6_short_pilot.yaml >> runs/logs/r3_t6_pilot.log 2>&1
[ -f "$PILOT" ] || { echo "$(date '+%d %T') pilot has no final.json; stop"; exit 1; }
if $PY - "$PILOT" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
a = {(g, k): d["acc"][g][str(k)] for g in ("A5", "PSL27") for k in (1, 2)}
print("pilot k*:", d["k_star"], "| check acc:", {f"{g}@{k}": v for (g, k), v in a.items()})
sys.exit(0 if all(v >= 0.99 for v in a.values()) else 1)
PYEOF
then
  echo "$(date '+%d %T') pilot PASSED; grid waits for the S4 width check"
else
  echo "$(date '+%d %T') pilot FAILED the k = 1/2 check; grid not started"; exit 0
fi
until /usr/bin/grep -q "S4 width check done" runs/logs/r3_s4.log; do sleep 120; done
echo "$(date '+%d %T') T6 grid start"
for w in 8 9 10; do $PY -m ttc_reasoning.strand_b.train.grid configs/strand_b/r3/t6_short.yaml >> runs/logs/r3_w$w.log 2>&1 & sleep 20; done
wait
echo "$(date '+%d %T') T6 grid done"
