#!/usr/bin/env bash
# Runs on the second Mac (M1 Pro 32 GB), from the unpacked bundle (see build_bundle.sh). Sets up a Python 3.14 venv
# with uv on first use, then runs the queue with WORKERS (default 3) workers. Round 3 (5 Dec):
#   b3_dsweep_s5 (S5 width sweep, 21)  ->  b3_s5_d64_1x (6)  ->  b3_d64_heads (A5 / S5 at 4x, 18)
# Earlier rounds' configs are still in configs/strand_b/m1/; pass them as arguments to run them.
# Re-running continues where it stopped (finished cells are skipped, an interrupted cell restarts).
# Results: runs/strand_b/<experiment>/<cell>/; logs in runs/logs/.
set -euo pipefail
cd "$(dirname "$0")"
# Works from the unpacked bundle (src/ next to this script) or from a repo checkout (scripts/m1/run.sh): in a
# checkout, run from the repo root so src/, configs/ and runs/ resolve there.
if [ ! -d src ] && [ -d ../../src/ttc_reasoning ]; then cd ../..; fi
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [ ! -x .venv/bin/python ]; then
  uv venv -q --python 3.14 .venv
  uv pip install -q --python .venv/bin/python "torch==2.15.0" "numpy==2.5.5" "pyyaml==6.0.4"
fi
PY=.venv/bin/python
export PYTHONPATH="$PWD/src"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8
$PY -c "import torch; assert torch.backends.mps.is_available(), 'MPS (Metal) not available'; print('torch', torch.__version__, 'MPS ok')"
mkdir -p runs/logs
QUEUE=${*:-configs/strand_b/m1/b3_dsweep_s5.yaml configs/strand_b/m1/b3_s5_d64_1x.yaml configs/strand_b/m1/b3_d64_heads.yaml}
# Each worker walks the whole queue in order; lock files keep two workers off one cell, and no worker idles
# at the end of a config while the other finishes.
worker() {
  local w=$1
  for cfg in $QUEUE; do
    tag=$(basename "$cfg" .yaml)
    echo "$(date '+%d %T') w$w start $tag: $($PY -m ttc_reasoning.strand_b.train.grid "$cfg" --dry-run | head -1)"
    $PY -m ttc_reasoning.strand_b.train.grid "$cfg" >> "runs/logs/m1_${tag}_w$w.log" 2>&1 || true
  done
  echo "$(date '+%d %T') w$w done: $(ls runs/strand_b/*/*/final.json 2>/dev/null | wc -l | tr -d ' ') cells finished in total"
}
for w in $(seq 0 $(( ${WORKERS:-3} - 1 ))); do worker "$w" & sleep 10; done
wait
echo "$(date '+%d %T') queue done. Pack the results with: bash collect.sh"
