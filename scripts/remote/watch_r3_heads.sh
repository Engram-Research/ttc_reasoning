#!/usr/bin/env bash
# Local watcher for the round-3 RTX 4090 pod (5 Dec; $0.89/h, $4.04 balance): pull results, weights and checkpoints
# every 30 min; stop when all 18 b3_d64_heads cells have final.json or at the budget deadline
# (21:10 AEDT; balance $2.18 at 18:55 runs out ~21:22 at $0.89/h, so the final pull ends with a >= 10 min margin), then interrupt the runs, pull once more, terminate the pod.
# Unfinished heads cells resume locally from ckpt.pt (same config). Pythia s1 was dropped at 17:10 (~7 h per leg on a
# shared 4090, over budget); its partial step8000 dir is still pulled.
cd "$(dirname "$0")/../.."
POD=f14yugfzokkd4e; H=root@103.196.86.108; P=11429
END=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-05 21:10" +%s)
SSH="ssh -p $P -o ConnectTimeout=20 -o ServerAliveInterval=30 -n"
n_done() { setopt nullglob 2>/dev/null; ls runs/strand_b/b3_d64_heads/*/final.json 2>/dev/null | wc -l | tr -d ' '; }
pull() {
  for e in b3_d64_heads p_pythia; do
    mkdir -p runs/strand_b/$e
    rsync -az --no-owner --no-group -e "ssh -p $P -o ConnectTimeout=20" --exclude .lock \
      "$H:/workspace/ttc_reasoning/runs/strand_b/$e/" runs/strand_b/$e/
  done
  rsync -az --no-owner --no-group -e "ssh -p $P -o ConnectTimeout=20" "$H:/workspace/ttc_reasoning/runs/logs/queue_r3_heads*" runs/logs/
  echo "$(date '+%T') pulled; $(n_done)/18 finished"
}
pull
while [ "$(date +%s)" -lt "$END" ]; do
  left=$(( END - $(date +%s) )); sleep $(( left < 1800 ? left : 1800 ))
  pull
  [ "$(n_done)" -ge 18 ] && break
done
$SSH $H "pkill -INT -f strand_b.train.grid; sleep 30; pkill -f strand_b.train.grid" || true
pull
uv run python -m ttc_reasoning.strand_b.remote.pods terminate $POD && echo "$(date '+%T') pod terminated"
