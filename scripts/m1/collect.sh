#!/usr/bin/env bash
# On the second Mac: pack results (finished and partial cells, logs) into ~/ttc_m1_results.tar.gz, to copy back and
# unpack in the repo root (tar xzf ttc_m1_results.tar.gz), which puts the cells under runs/strand_b/.
set -euo pipefail
cd "$(dirname "$0")"
tar czf "$HOME/ttc_m1_results.tar.gz" --exclude .lock runs
echo "wrote $HOME/ttc_m1_results.tar.gz ($(du -h "$HOME/ttc_m1_results.tar.gz" | cut -f1))"
