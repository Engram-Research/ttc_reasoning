#!/usr/bin/env bash
# One-off (30 Nov): move the local E3 seed-0 cells (L24, L32; MPS ~6k steps/h) to pod b (~30k steps/h) right after
# each one's next checkpoint. They come back with their checkpoints in the final pull (final_pull_b.sh).
set -uo pipefail
cd "$(dirname "$0")/../.."
O="-o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30"
W=/workspace/ttc_reasoning
PORT=${PORT:-31332}  # pod p-e3 (pod b was terminated 17:56)
log() { echo "$(date '+%T') $*"; }
move() {  # $1 depth
  local cell=b1_depth_form/A5_direct_L$1_d128_rope_k512_s0 d pid t0
  d=runs/strand_b/$cell
  pid=$(python3 -c "import json;print(json.load(open('$d/.lock'))['pid'])")
  t0=$(stat -f %m $d/ckpt.pt)
  log "L$1: waiting for a checkpoint newer than $(date -r $t0 +%T) (pid $pid)"
  while [ -z "${NOWAIT:-}" ] && [ "$(stat -f %m $d/ckpt.pt)" -le "$t0" ]; do
    [ -f $d/final.json ] && { log "L$1 finished locally; not moved"; return; }
    sleep 10
  done
  sleep 10
  ssh -n -p ${PORT} $O root@81.27.69.178 true || { log "L$1: pod unreachable; NOT stopping the local cell"; return; }
  kill $pid; sleep 5; rm -f $d/.lock
  log "L$1: stopped locally at $(tail -1 $d/metrics.jsonl | cut -c1-40)"
  ssh -n -p ${PORT} $O root@81.27.69.178 "mkdir -p $W/runs/strand_b/$cell"
  rsync -a --no-owner --no-group --exclude .lock -e "ssh -p ${PORT} $O" $d/ root@81.27.69.178:$W/runs/strand_b/$cell/ || { log "L$1 push failed"; return; }
  scp -q -P ${PORT} $O configs/strand_b/remote/b1_depth_form_s0_L$1_mv.yaml root@81.27.69.178:$W/configs/strand_b/remote/
  ssh -n -p ${PORT} $O root@81.27.69.178 "cd $W && source /workspace/venv/bin/activate && (setsid nohup python -m ttc_reasoning.strand_b.train.grid configs/strand_b/remote/b1_depth_form_s0_L$1_mv.yaml > runs/logs/l$1_s0_moved.log 2>&1 < /dev/null &)"
  for i in $(seq 1 30); do
    sleep 10
    ssh -n -p ${PORT} $O root@81.27.69.178 "grep -m1 resumed $W/runs/logs/l$1_s0_moved.log" && { log "L$1 resumed on pod b"; return; }
  done
  log "L$1: no resume line after 5 min"
}
move 24 &
move 32 &
wait
