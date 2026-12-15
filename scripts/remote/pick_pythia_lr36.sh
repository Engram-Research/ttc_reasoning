#!/usr/bin/env bash
# E4 pod b (30 Nov): after p_pythia_end2, picks the seed-1 lr for step36000 (best seed-0 k*, ties -> 1e-4, then
# the lower lr) and writes configs/strand_b/remote/p_pythia_s1_b.yaml from the template.
source "$(dirname "$0")/common.sh"
LR=$(python - <<'PY'
import json
from pathlib import Path
best = {}
for lr in ["0.0003", "0.0001", "3e-05"]:
  f = Path(f"runs/strand_b/p_pythia/A5_direct_pythia-410m@step36000_pretrained_k128_s0_bf16_lr{lr}/final.json")
  if f.exists():
    best[lr] = json.loads(f.read_text())["k_star"]
top = max(best.values())
pick = "0.0001" if best.get("0.0001") == top else min((lr for lr, k in best.items() if k == top), key=float)
print({"0.0003": "3.0e-4", "0.0001": "1.0e-4", "3e-05": "3.0e-5"}[pick])
PY
)
sed "s/LR36/$LR/" configs/strand_b/remote/p_pythia_s1_b_template.yaml > configs/strand_b/remote/p_pythia_s1_b.yaml
echo "step36000 seed-1 lr: $LR"
