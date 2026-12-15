#!/usr/bin/env bash
# One-off (30 Nov): move E3 L32 s1 from pod a to pod b right after its next checkpoint, then terminate pod a.
set -uo pipefail
cd "$(dirname "$0")/../.."
O=(-o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30)
A=(root@103.196.86.173 10751); B=(root@81.27.69.178 31861)
CELL=b1_depth_form/A5_direct_L32_d128_rope_k512_s1
W=/workspace/ttc_reasoning
sa() { ssh -n -p ${A[1]} "${O[@]}" ${A[0]} "$@"; }
sb() { ssh -n -p ${B[1]} "${O[@]}" ${B[0]} "$@"; }
log() { echo "$(date '+%T') $*"; }
t0=$(sa "stat -c %Y $W/runs/strand_b/$CELL/ckpt.pt")
log "waiting for a checkpoint newer than $t0"
while :; do
  t=$(sa "stat -c %Y $W/runs/strand_b/$CELL/ckpt.pt" 2>/dev/null)
  [ -n "$t" ] && [ "$t" -gt "$t0" ] && break
  sleep 20
done
sleep 10
log "new checkpoint ($t); stopping everything on pod a"
sa 'pkill -f "[r]un_queue[.]sh"; pkill -f "[t]rain[.]grid"; sleep 5; pgrep -fc "[t]rain[.]grid" || true'
log "pulling pod a results (weights, no ckpt) and the L32 cell with its checkpoint"
rsync -a --no-owner --no-group -e "ssh -p ${A[1]} ${O[*]}" --exclude ckpt.pt --exclude ckpt.tmp --exclude .lock ${A[0]}:$W/runs/ runs/ || { log "pull failed; pod a NOT terminated"; exit 1; }
mkdir -p runs/pod_ckpt/$CELL
rsync -a -e "ssh -p ${A[1]} ${O[*]}" --exclude .lock ${A[0]}:$W/runs/strand_b/$CELL/ runs/pod_ckpt/$CELL/ || { log "ckpt pull failed; pod a NOT terminated"; exit 1; }
log "pushing the cell and config to pod b"
sb "mkdir -p $W/runs/strand_b/$CELL"
rsync -a -e "ssh -p ${B[1]} ${O[*]}" runs/pod_ckpt/$CELL/ ${B[0]}:$W/runs/strand_b/$CELL/ || { log "push failed; pod a NOT terminated"; exit 1; }
scp -q -P ${B[1]} "${O[@]}" configs/strand_b/remote/b1_depth_form_s1_mv.yaml ${B[0]}:$W/configs/strand_b/remote/
sb "cd $W && source /workspace/venv/bin/activate && (setsid nohup python -m ttc_reasoning.strand_b.train.grid configs/strand_b/remote/b1_depth_form_s1_mv.yaml > runs/logs/l32_s1_moved.log 2>&1 < /dev/null &)"
for i in $(seq 1 30); do
  sleep 10
  if sb "grep -q resumed $W/runs/logs/l32_s1_moved.log"; then
    log "resumed on pod b: $(sb "grep resumed $W/runs/logs/l32_s1_moved.log")"
    .venv/bin/python -m ttc_reasoning.strand_b.remote.pods terminate 9urpjx1gqhisua && log "pod a terminated"
    exit 0
  fi
done
log "no resume line on pod b after 5 min; pod a NOT terminated"; sb "tail -n 20 $W/runs/logs/l32_s1_moved.log"; exit 1
