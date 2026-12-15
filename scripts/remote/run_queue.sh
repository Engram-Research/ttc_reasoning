#!/usr/bin/env bash
# Keep the GPU busy: WORKERS processes walk the queue's YAML grids in order, each cell claimed by exactly
# one worker (lock files), until nothing is left. Passes repeat so D-int cells deferred for a missing parent
# run once the parent exists. Data is sampled online (no data files to stage); pretrained weights are
# prefetched in the background. "!" lines in the queue are shell commands run by worker 0 in order.
#   bash scripts/remote/run_queue.sh QUEUE_FILE [WORKERS]       (normally via large.sh / small.sh)
# AUTO_STOP=1 stops the pod (runpodctl) when the queue is empty; the network volume keeps the results.
# NGPUS=n (multi-GPU pod) pins worker i to GPU i mod n.
source "$(dirname "$0")/common.sh"
QUEUE=${1:?queue file}; WORKERS=${2:-1}; MAX_PASSES=${MAX_PASSES:-20}
QT="python -m ttc_reasoning.strand_b.remote.queue_tools"
tag=$(basename "$QUEUE" .txt)

$QT clean-locks "$QUEUE"  # no worker is running yet, so every lock is stale (preempted pod)
nohup $QT prefetch "$QUEUE" > "$LOGS/${tag}_prefetch.log" 2>&1 &

worker() {
  local id=$1 pass=0 prev=-1 todo running line
  if [ "${NGPUS:-1}" -gt 1 ]; then export CUDA_VISIBLE_DEVICES=$((id % NGPUS)); fi
  while [ $pass -lt "$MAX_PASSES" ]; do
    pass=$((pass + 1))
    echo "=== worker $id pass $pass $(date '+%F %T')"
    while IFS= read -r line || [ -n "$line" ]; do
      line=${line%%#*}; line=$(echo "$line" | xargs)
      [ -z "$line" ] && continue
      if [ "${line:0:1}" = "!" ]; then
        [ "$id" = 0 ] && { echo "--- cmd: ${line:1}"; bash -c "${line:1}" || echo "--- cmd failed"; }
      else
        echo "--- grid: $line"
        python -m ttc_reasoning.strand_b.train.grid "$line" || echo "--- grid exited $? (failed cells logged to failed.json)"
      fi
    done < "$QUEUE"
    read -r todo running < <($QT remaining "$QUEUE")
    echo "=== worker $id: $todo cells left, $running running"
    [ "$todo" -eq 0 ] && break
    if [ "$todo" -eq "$prev" ]; then
      [ "$running" -eq 0 ] && { echo "=== worker $id: no progress and nothing running; stopping"; break; }
      sleep 60  # another worker holds the cells (or their parents); wait for it
    fi
    prev=$todo
  done
}

pids=()
for i in $(seq 0 $((WORKERS - 1))); do
  worker "$i" > "$LOGS/${tag}_worker$i.log" 2>&1 &
  pids+=($!)
  sleep 20  # stagger start-up (compile, model load)
done
wait "${pids[@]}"
$QT status "$QUEUE" | tee "$LOGS/${tag}_status.txt"
if [ "${AUTO_STOP:-0}" = 1 ] && [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
  echo "queue finished, stopping pod $RUNPOD_POD_ID"
  runpodctl stop pod "$RUNPOD_POD_ID"
fi
