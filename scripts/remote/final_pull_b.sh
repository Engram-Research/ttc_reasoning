#!/usr/bin/env bash
# One-off (30 Nov): before the RunPod credit runs out (~21:40), pull everything from pod b, including the
# checkpoints (weights + optimiser) of unfinished Tier X cells so they can resume elsewhere, then terminate it.
# Also stops early once nothing trains any more. Cancel with: pkill -f final_pull_b.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
AT=${AT:-21:05}
O="-o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30"
# stop at AT, or earlier once no training process is left on the pod (two checks in a row, 2 min apart)
idle=0
while [ "$(date +%H:%M)" != "$AT" ]; do
  n=$(ssh -n -p 31861 $O root@81.27.69.178 'pgrep -fc "[t]rain[.]grid"' 2>/dev/null)
  if [ "$n" = "0" ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 2 ] && { echo "$(date +%T) no training left on pod b"; break; }
  sleep 120
done
echo "$(date +%T) final pull"
ok=1
rsync -a --no-owner --no-group -e "ssh -p 31861 $O" --exclude ckpt.tmp --exclude .lock --exclude 'strand_b/p_*/*/ckpt.pt' \
  root@81.27.69.178:/workspace/ttc_reasoning/runs/ runs/ || ok=0
[ $ok = 1 ] || rsync -a --no-owner --no-group -e "ssh -p 31861 $O" --exclude ckpt.tmp --exclude .lock --exclude 'strand_b/p_*/*/ckpt.pt' \
  root@81.27.69.178:/workspace/ttc_reasoning/runs/ runs/ && ok=1
if [ $ok = 1 ]; then
  echo "$(date +%T) pulled; terminating pod b"
  .venv/bin/python -m ttc_reasoning.strand_b.remote.pods terminate ge1ckoxa5jyv07
else
  echo "$(date +%T) pull failed twice; pod b NOT terminated"
fi
