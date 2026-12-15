#!/usr/bin/env bash
# B-C6 a and c on an Apple-silicon Mac (Metal / MPS). Sets up a venv on first use, then runs the grids in order:
#   bc6c (T6, 21 cells)  ->  bc6a (T3 + T4, 42 cells)
# Cells run seed 0 first, so the first cells of each grid double as its learnability check: if a task's
# metrics.jsonl still shows k_cur 2 at accuracy ~chance after ~5k steps, stop and fix the task before the rest.
# (The optional `pilot` grid is the same check at 20k steps without the NoPE/seed arms.)
# Re-running continues where it stopped (finished cells are skipped, an interrupted cell resumes from its
# checkpoint). Results: runs/<grid>/<cell>/{config.json, metrics.jsonl, final.json, model.pt}; logs in logs/.
#
#   bash run.sh                 # bc6c, then bc6a
#   bash run.sh bc6a            # one grid
#   WORKERS=2 bash run.sh bc6c  # two processes on one grid (an M1 GPU is usually saturated by one; try it)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi
.venv/bin/python -c "import torch; assert torch.backends.mps.is_available(), 'MPS (Metal) not available'; print('torch', torch.__version__, 'MPS ok')"
GRIDS=${*:-bc6c bc6a}
W=${WORKERS:-1}
mkdir -p logs
export PYTORCH_ENABLE_MPS_FALLBACK=1  # any op without an MPS kernel falls back to CPU instead of failing
for g in $GRIDS; do
  echo "$(date +%T) grid $g: $(.venv/bin/python train.py --grid "$g" --list | wc -l | tr -d ' ') cells, $W worker(s)"
  for w in $(seq 0 $((W - 1))); do
    # caffeinate keeps the Mac awake (not the display) while the grid runs
    caffeinate -i .venv/bin/python train.py --grid "$g" > "logs/${g}_w$w.log" 2>&1 &
    sleep 5
  done
  wait
  echo "$(date +%T) grid $g done: $(ls runs/"$g"/*/final.json 2>/dev/null | wc -l | tr -d ' ') finished, $(ls runs/"$g"/*/failed.json 2>/dev/null | wc -l | tr -d ' ') failed"
done
