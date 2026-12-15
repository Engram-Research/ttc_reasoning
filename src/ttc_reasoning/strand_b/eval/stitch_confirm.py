"""Confirm the best stitch schedules from a screen (stitch.py) on fresh samples.

The screen picks the best of many schedules on 256 samples per k, so its top gains are partly selection
luck. This re-evaluates the baseline and the top-N schedules per model on a fresh, larger sample (the
same samples for every schedule, so differences are paired) at finer k between k* and 2 k*.

  python -m ttc_reasoning.strand_b.eval.stitch_confirm RUN_DIR [...] --screens runs/strand_b/p_stitch ... --out runs/strand_b/p_stitch_confirm
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.common.device import get_device
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k
from ttc_reasoning.strand_b.eval.stitch import KS, schedule
from ttc_reasoning.strand_b.models.pretrained import PretrainedLM, load_model
from ttc_reasoning.strand_b.tasks.groups import get_group
from torch import nn


def screen_rows(name: str, screens: list[Path]) -> tuple[int, list[dict]]:
  """Baseline k* and all stitched rows for one model, merged over screens (deduplicated by x, y, r)."""
  base, rows = None, {}
  for d in screens:
    f = d / f"{name}.json"
    if not f.exists():
      continue
    data = json.loads(f.read_text())
    base = data[0]["k_star"] if base is None else base
    for r in data[1:]:
      rows.setdefault((r["x"], r["y"], r["r"]), r)
  return base, list(rows.values())


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("runs", nargs="+", type=Path)
  ap.add_argument("--screens", nargs="+", type=Path, required=True)
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/p_stitch_confirm"))
  ap.add_argument("--top", type=int, default=3)
  ap.add_argument("--n", type=int, default=1024)
  ap.add_argument("--seed", type=int, default=20261127)  # differs from the screen's sample stream
  args = ap.parse_args()
  device = get_device()
  args.out.mkdir(parents=True, exist_ok=True)
  for run in args.runs:
    base_k, rows = screen_rows(run.name, args.screens)
    if base_k is None or base_k >= max(KS):
      continue
    nk = next(k for k in KS if k > base_k)
    top = sorted(rows, key=lambda r: r["curve"].get(str(nk), 0.0), reverse=True)[: args.top]
    ks = sorted({min(max(KS), round(base_k * f)) for f in (1, 1.25, 1.5, 1.75, 2)})
    cfg = json.loads((run / "config.json").read_text())
    group = get_group(cfg["group"])
    model = load_model(run / "model.pt", device)
    blocks = model._layers if isinstance(model, PretrainedLM) else list(model.blocks)
    L = len(blocks)
    out = []
    for r in [{"x": None, "y": None, "r": 1}] + top:
      s = list(range(L)) if r["x"] is None else schedule(L, r["x"], r["y"], r["r"])
      if isinstance(model, PretrainedLM):
        model.set_layer_schedule(s)
      else:
        model.blocks = nn.ModuleList(blocks[i] for i in s)
        model.depth = len(s)
      rng = np.random.default_rng(args.seed)
      with torch.no_grad():
        acc = {k: round(accuracy_at_k(model, group, "direct", k, args.n, rng, device), 4) for k in ks}
      screen = None if r["x"] is None else round(r["curve"].get(str(nk), 0.0), 3)
      out.append({"x": r["x"], "y": r["y"], "r": r["r"], "depth": len(s), "acc": acc, f"screen_acc_{nk}": screen})
      label = "baseline" if r["x"] is None else f"L{r['x']}-{r['y']} x{r['r']}"
      print(f"{run.name} {label:12s} depth={len(s)} screen@{nk}={screen} {acc}", flush=True)
    (args.out / f"{run.name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
  main()
