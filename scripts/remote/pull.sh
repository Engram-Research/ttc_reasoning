#!/usr/bin/env bash
# Pod -> local: results (config, metrics, final, stitch, bench, logs) and Tier X / Tier M weights (small).
# Tier P weights (strand_b/p_*/, 0.7-3.4 GB each in bf16) only with --with-models.
#   bash scripts/remote/pull.sh root@HOST PORT [--with-models]
set -euo pipefail
SRC=${1:?root@host}; PORT=${2:?ssh port}; MODELS=${3:-}
cd "$(dirname "$0")/../.."
ex=(--exclude ckpt.pt --exclude ckpt.tmp --exclude .lock)
[ "$MODELS" = "--with-models" ] || ex+=(--exclude "strand_b/p_*/*/model.pt")
rsync -az --no-owner --no-group -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new" "${ex[@]}" "$SRC:/workspace/ttc_reasoning/runs/" runs/
echo "pulled into runs/"
