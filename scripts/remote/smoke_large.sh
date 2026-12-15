#!/usr/bin/env bash
# Large pod smoke test (~15 min): Qwen3-0.6B direct/CoT/D-int, KV-cache check, stitching, random init,
# Tier P kill+resume, Tier M build.
source "$(dirname "$0")/common.sh"
python -m ttc_reasoning.strand_b.remote.smoke large 2>&1 | tee "$LOGS/smoke_large.log"
