# Sourced by the scripts in scripts/remote. Pod layout: everything persistent lives on the network volume
# mounted at /workspace (repo, venv, HF cache, compile cache, runs), so a stopped/preempted pod resumes.
set -euo pipefail
if [ -d /workspace ]; then
  export REPO=${REPO:-/workspace/ttc_reasoning}
  export VENV=${VENV:-/workspace/venv}
  export HF_HOME=${HF_HOME:-/workspace/hf}
  export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/workspace/cache/inductor}
else  # local (macOS): repo venv
  export REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
  export VENV=${VENV:-$REPO/.venv}
fi
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export LOGS=$REPO/runs/logs
mkdir -p "$LOGS"
cd "$REPO"
if [ -f "$VENV/bin/activate" ]; then source "$VENV/bin/activate"; fi
