#!/usr/bin/env bash
# One-time pod setup (idempotent; rerun after a pod is recreated on the same volume).
#   bash scripts/remote/setup.sh
source "$(dirname "$0")/common.sh"
command -v uv >/dev/null || pip install -q uv
[ -x "$VENV/bin/python" ] || uv venv --python 3.14 "$VENV"
source "$VENV/bin/activate"
uv pip install -q -e ".[dev]"
mkdir -p "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR"
python - <<'PY'
import torch
assert torch.cuda.is_available(), "no CUDA device visible"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} CUDA {torch.version.cuda} | {p.name} {p.total_memory / 2**30:.0f} GB | bf16 {torch.cuda.is_bf16_supported()}")
PY
df -h /workspace | tail -1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
