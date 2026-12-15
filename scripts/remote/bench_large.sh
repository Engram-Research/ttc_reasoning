#!/usr/bin/env bash
# 30-minute H100 benchmark: throughput (tokens/s, MFU, memory) for the Tier P panel and Tier M shapes,
# eval cost, projected $ per cell, then a Qwen3-0.6B convergence probe. Writes runs/bench/remote_bench_*.json.
#   bash scripts/remote/bench_large.sh [--usd-per-hour 2.69]
source "$(dirname "$0")/common.sh"
python -m ttc_reasoning.strand_b.remote.bench --minutes 30 "$@" 2>&1 | tee "$LOGS/bench_large.log"
