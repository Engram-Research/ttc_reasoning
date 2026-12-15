#!/usr/bin/env bash
# One-off (30 Nov): pod p-e3 (E3 seed 0 L24/L32, moved from the Mac 18:55). Before the credit runs out, pull everything, including the
# checkpoints (weights + optimiser) of unfinished Tier X cells so they can resume elsewhere, then terminate it.
# Also stops early once nothing trains any more. Cancel with: pkill -f final_pull_pe3.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
AT=${AT:-21:30}
O="-o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30"
# stop at AT, or earlier once no training process is left on the pod (two checks in a row, 2 min apart)
idle=0
while [ "$(date +%H:%M)" != "$AT" ]; do
  n=$(ssh -n -p 31332 $O root@81.27.69.178 'pgrep -fc "[t]rain[.]grid"' 2>/dev/null)
  if [ "$n" = "0" ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 2 ] && { echo "$(date +%T) no training left on pod p-e3"; break; }
  sleep 120
done
echo "$(date +%T) final pull"
ok=1
rsync -a --no-owner --no-group -e "ssh -p 31332 $O" --exclude ckpt.tmp --exclude .lock --exclude 'strand_b/p_*/*/ckpt.pt' \
  root@81.27.69.178:/workspace/ttc_reasoning/runs/ runs/ || ok=0
[ $ok = 1 ] || rsync -a --no-owner --no-group -e "ssh -p 31332 $O" --exclude ckpt.tmp --exclude .lock --exclude 'strand_b/p_*/*/ckpt.pt' \
  root@81.27.69.178:/workspace/ttc_reasoning/runs/ runs/ && ok=1
if [ $ok = 1 ]; then
  echo "$(date +%T) pulled; terminating pod p-e3"
  .venv/bin/python -m ttc_reasoning.strand_b.remote.pods terminate 5bnhmk4bvg7veh
else
  echo "$(date +%T) pull failed twice; pod p-e3 NOT terminated"
fi
# resume unfinished E3 seed-0 cells locally (from the checkpoints just pulled)
cd "$(dirname "$0")/../.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
for c in "b1_depth_form_local.yaml L32" "b1_depth_form_local_fill.yaml L24"; do set -- $c
  d=runs/strand_b/b1_depth_form/A5_direct_$2_d128_rope_k512_s0
  if [ ! -f $d/final.json ]; then
    rm -f $d/.lock
    nohup caffeinate -i .venv/bin/python -m ttc_reasoning.strand_b.train.grid configs/strand_b/$1 > runs/logs/local_depth_form_resume2_$2.log 2>&1 < /dev/null &
    echo "$(date +%T) $2 s0 resumed locally"; sleep 15
  fi
done
