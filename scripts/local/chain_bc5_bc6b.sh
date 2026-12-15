#!/usr/bin/env bash
# Local (MPS): B-C6(b) length extrapolation and B-C5 interventions, eval-only on saved models. Waits until the
# local training queue (E6 b1_dint_controls, E1 b1_shapes_l8) has released the GPU, then runs the evals one after
# the other (28 Nov: side by side they filled the 64 GB MPS limit on this 48 GB Mac and both stopped out of memory).
# Both skip models whose output file exists, so the chain can be re-run.
cd "$(dirname "$0")/../.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8  # cap MPS at the recommended working set (~37 GB), not 1.7x; low must stay <= high
while pgrep -f "[b]1_dint_controls.yaml" > /dev/null || pgrep -f "[b]1_shapes_l8.yaml" > /dev/null; do sleep 300; done
echo "$(date +%T) GPU free, starting bc6b, then bc5"
EXPS=$(ls -d runs/strand_b/b1_*/ runs/strand_b/m_*/ | grep -v b1_pilot)
.venv/bin/python -m ttc_reasoning.strand_b.eval.length_extrap $EXPS --out runs/strand_b/bc6b_length >> runs/logs/local_bc6b.log 2>&1
.venv/bin/python -m ttc_reasoning.strand_b.eval.interventions $EXPS --out runs/strand_b/bc5_interventions >> runs/logs/local_bc5.log 2>&1
# Tier P CoT (Qwen3-0.6B, A5): the same interventions, after the Tier X models (cached generation, ~2 GB weights)
.venv/bin/python -m ttc_reasoning.strand_b.eval.interventions runs/strand_b/p_main --allow-pretrained --k-max 128 --out runs/strand_b/bc5_interventions >> runs/logs/local_bc5.log 2>&1
echo "$(date +%T) bc5 and bc6b done"
