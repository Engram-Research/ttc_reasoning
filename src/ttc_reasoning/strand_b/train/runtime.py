"""Training runtime shared by the B1 and D-int trainers: precision, compilation, checkpoint/resume.

Precision is strict fp32 unless a config sets `amp: bf16`. On CUDA, TF32 matmuls are enabled only
together with bf16, so fp32 cells on CUDA match local MPS fp32 cells in arithmetic precision (Tier X
results stay comparable across machines; reduced precision could shorten the composition chains a
model can carry). Tiers M and P opt into bf16; the precision check (configs/strand_b/remote/
b1_precision.yaml) measures the effect. torch.compile defaults to on for CUDA ("auto"); it fuses
kernels but does not change precision. TTC_NO_COMPILE=1 disables compilation globally.

Checkpoints hold everything needed to continue a cell after preemption: model and optimiser state,
the trainer's loop state and all RNG states. They are written atomically (tmp file + rename) every
`ckpt_every_s` seconds and deleted once final.json and model.pt exist. `ckpt_overwrite` deletes the old
checkpoint before writing the new one, for cells whose checkpoint does not fit twice on the volume (a 1.7B
model's is ~21 GB against a 60 GB pod quota, which free-space queries on the network volume do not show);
a crash mid-write then loses the checkpoint, which beats a full disk killing the run.
"""

import contextlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def resolve_amp(amp: str, device: torch.device) -> torch.dtype | None:
  dtype = {"bf16": torch.bfloat16, "none": None}[amp]
  if dtype is not None and device.type != "cuda":
    raise ValueError("bf16 autocast is for CUDA runs only; local runs stay fp32")
  return dtype


def resolve_flag(value: str | bool, device: torch.device) -> bool:
  if isinstance(value, bool):
    return value
  return device.type == "cuda" if value == "auto" else value.lower() in ("1", "true", "yes")


def amp_ctx(device: torch.device, dtype: torch.dtype | None):
  return torch.autocast(device.type, dtype=dtype) if dtype is not None else contextlib.nullcontext()


def configure(device: torch.device, amp_dtype: torch.dtype | None) -> None:
  if device.type == "cuda":
    tf32 = amp_dtype is not None
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")


def maybe_compile(fn, enabled: bool):
  if not enabled or os.environ.get("TTC_NO_COMPILE") == "1":
    return fn
  return torch.compile(fn, dynamic=True)


def make_optimizer(params, lr: float, weight_decay: float, device: torch.device) -> torch.optim.Optimizer:
  kw = {"fused": True} if device.type == "cuda" else {}
  return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98), **kw)


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
  if device.type == "cuda":
    return {k: v.pin_memory().to(device, non_blocking=True) for k, v in batch.items()}
  return {k: v.to(device) for k, v in batch.items()}


def micro_batches(input_ids: torch.Tensor, labels: torch.Tensor, micro_tokens: int):
  """Split a batch along the batch dimension so each chunk holds about `micro_tokens` tokens."""
  n = 1 if micro_tokens <= 0 else max(1, -(-input_ids.numel() // micro_tokens))
  n = min(n, input_ids.shape[0])
  return list(zip(input_ids.chunk(n), labels.chunk(n)))


def rng_state(**np_rngs: np.random.Generator) -> dict:
  out = {"torch": torch.get_rng_state(), "np": {k: g.bit_generator.state for k, g in np_rngs.items()}}
  if torch.cuda.is_available():
    out["cuda"] = torch.cuda.get_rng_state_all()
  return out


def set_rng_state(state: dict, **np_rngs: np.random.Generator) -> None:
  # checkpoints are loaded with map_location=device; RNG states must be CPU byte tensors
  torch.set_rng_state(state["torch"].cpu())
  if "cuda" in state and torch.cuda.is_available():
    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
  for k, g in np_rngs.items():
    g.bit_generator.state = state["np"][k]


def open_log(path: Path, resume_step: int | None):
  """metrics.jsonl for appending; on resume, rows logged after the checkpoint (replayed) are dropped first."""
  if resume_step is None:
    return path.open("w")
  rows = path.read_text().splitlines() if path.exists() else []
  path.write_text("".join(r + "\n" for r in rows if json.loads(r)["step"] <= resume_step))
  return path.open("a")


class Checkpointer:
  def __init__(self, out_dir: Path, every_s: float, overwrite: bool = False):
    self.path = out_dir / "ckpt.pt"
    self.every_s = every_s
    self.overwrite = overwrite
    self.last = time.monotonic()

  def due(self) -> bool:
    return self.every_s > 0 and time.monotonic() - self.last >= self.every_s

  def save(self, state: dict) -> None:
    tmp = self.path.with_suffix(".tmp")
    if self.overwrite:
      self.path.unlink(missing_ok=True)
    torch.save(state, tmp)
    os.replace(tmp, self.path)
    self.last = time.monotonic()

  def load(self, device) -> dict | None:
    if not self.path.exists():
      return None
    return torch.load(self.path, map_location=device, weights_only=False)

  def clear(self) -> None:
    self.path.unlink(missing_ok=True)
    self.path.with_suffix(".tmp").unlink(missing_ok=True)
