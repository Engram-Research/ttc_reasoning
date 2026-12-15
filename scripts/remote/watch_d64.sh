#!/usr/bin/env bash
# Local watcher for the d64 RTX 5090 pod (1 Dec, review round): pull results, weights and checkpoints every 30 min;
# stop when all 9 cells have final.json or at the budget deadline (19:40 AEDT, ~4.75 h after the 14:55 start),
# then interrupt the runs, pull once more and terminate the pod. Unfinished cells resume locally from ckpt.pt.
cd "$(dirname "$0")/../.."
POD=uez4pcg55r711a; H=root@149.36.1.176; P=15530
END=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-01 19:40" +%s)
SSH="ssh -p $P -o ConnectTimeout=20 -o ServerAliveInterval=30 -n"
pull() {
  rsync -az --no-owner --no-group -e "ssh -p $P -o ConnectTimeout=20" --exclude .lock \
    "$H:/workspace/ttc_reasoning/runs/strand_b/b2_d64_heads/" runs/strand_b/b2_d64_heads/
  rsync -az --no-owner --no-group -e "ssh -p $P -o ConnectTimeout=20" "$H:/workspace/ttc_reasoning/runs/logs/queue_d64*" runs/logs/
  echo "$(date '+%T') pulled; $(ls runs/strand_b/b2_d64_heads/*/final.json 2>/dev/null | wc -l | tr -d ' ')/9 finished"
}
pull
while [ "$(date +%s)" -lt "$END" ]; do
  left=$(( END - $(date +%s) )); sleep $(( left < 1800 ? left : 1800 ))
  pull
  [ "$(ls runs/strand_b/b2_d64_heads/*/final.json 2>/dev/null | wc -l | tr -d ' ')" -ge 9 ] && break
done
$SSH $H "pkill -INT -f strand_b.train.grid; sleep 20; pkill -f strand_b.train.grid" || true
pull
uv run python -m ttc_reasoning.strand_b.remote.pods terminate $POD && echo "$(date '+%T') pod terminated"
