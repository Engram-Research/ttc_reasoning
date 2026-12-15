#!/usr/bin/env bash
# Local -> pod: code and configs (never runs/, weights, .env or runpod.json).
#   bash scripts/remote/push.sh root@HOST PORT
set -euo pipefail
DEST=${1:?root@host}; PORT=${2:?ssh port}
cd "$(dirname "$0")/../.."
rsync -az --no-owner --no-group --delete-after -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new" \
  --exclude .git --exclude .venv --exclude runs --exclude data --exclude '*.pt' --exclude .env \
  --exclude runpod.json --exclude '__pycache__' --exclude '.*_cache' --exclude docs/reference/papers \
  ./ "$DEST:/workspace/ttc_reasoning/"
echo "pushed to $DEST:/workspace/ttc_reasoning"
