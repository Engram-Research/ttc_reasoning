#!/usr/bin/env bash
# Small pod smoke test (~5 min): S4/PSL27 cells, bf16 path, TF32 policy, kill+resume, parallel locks, pytest.
source "$(dirname "$0")/common.sh"
python -m ttc_reasoning.strand_b.remote.smoke small 2>&1 | tee "$LOGS/smoke_small.log"
