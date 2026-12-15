"""Post-training layer stitching (zero-shot): re-run blocks x..y of a trained untied model.

Schedule 0..y, then (r-1) more passes over x..y, then y+1..L-1. No parameters change; only the
order of block applications. Baseline is the identity schedule. Direct format only. Works on Tier X/M
Transformers and on Tier P models (PretrainedLM.set_layer_schedule).

  python -m ttc_reasoning.strand_b.eval.stitch RUN_DIR [RUN_DIR ...] --out runs/strand_b/b1_stitch
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ttc_reasoning.common.device import get_device
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, k_star
from ttc_reasoning.strand_b.models.pretrained import PretrainedLM, load_model
from ttc_reasoning.strand_b.tasks.groups import get_group

KS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]


def schedule(n_layers: int, x: int, y: int, r: int) -> list[int]:
  return list(range(y + 1)) + list(range(x, y + 1)) * (r - 1) + list(range(y + 1, n_layers))


def curve(model, base_blocks, sched, group, device, n: int, seed: int) -> dict[int, float]:
  if isinstance(model, PretrainedLM):
    model.set_layer_schedule(sched)
  else:
    model.blocks = nn.ModuleList(base_blocks[i] for i in sched)
    model.depth = len(sched)
  rng = np.random.default_rng(seed)
  out = {}
  for k in KS:
    out[k] = accuracy_at_k(model, group, "direct", k, n, rng, device)
    if out[k] < 0.5:  # far below threshold; longer k only gets worse
      break
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("runs", nargs="+", type=Path)
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/b1_stitch"))
  ap.add_argument("--n", type=int, default=512)
  ap.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4])
  ap.add_argument("--repeats", type=int, nargs="+", default=[2, 3])
  args = ap.parse_args()
  device = get_device()
  args.out.mkdir(parents=True, exist_ok=True)
  for run in args.runs:
    if (args.out / f"{run.name}.json").exists() or not (run / "model.pt").exists():
      continue
    cfg = json.loads((run / "config.json").read_text())
    group = get_group(cfg["group"])
    model = load_model(run / "model.pt", device)
    base = model._layers if isinstance(model, PretrainedLM) else list(model.blocks)
    L = len(base)
    if device.type == "cuda" and cfg.get("amp") == "bf16":
      model = model.to(torch.bfloat16)
    rows = []
    c = curve(model, base, list(range(L)), group, device, args.n, 0)
    rows.append({"x": None, "y": None, "r": 1, "k_star": k_star(c), "curve": c})
    print(run.name, "baseline", k_star(c), flush=True)
    for w in args.widths:
      for x in range(0, L - w + 1):
        for r in args.repeats:
          s = schedule(L, x, x + w - 1, r)
          c = curve(model, base, s, group, device, args.n, 0)
          rows.append({"x": x, "y": x + w - 1, "r": r, "k_star": k_star(c), "curve": c})
          print(run.name, f"x={x} y={x + w - 1} r={r}", k_star(c), flush=True)
    (args.out / f"{run.name}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
  main()
