"""Eval-only probes of saved models: accuracy at every integer k in a range, on a large fresh sample.

The training-time eval uses a coarse k grid and n = 256-512, so k* is only bracketed to a grid step and
length-specific holes (accuracy dips at some k but not at larger ones, seen in S4 plain CoT L8 s1/s2)
are invisible or under-resolved. This re-scores each run in its own format at k_min..k_max (step 1, or
geometric when --ratio is given) with --n words per k, the same samples for every run of a group so
differences are paired. Per run it writes the curve, the first k below 0.9 and every hole (a k below
0.9 followed by a k >= 0.9).

  python -m ttc_reasoning.strand_b.eval.probe RUN_DIR [...] --k-min 1 --k-max 64 --n 2048 --out runs/strand_b/probe
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.common.device import get_device
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, kv_batch
from ttc_reasoning.strand_b.models.pretrained import load_model
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.train.trainer import seq_len


def k_range(k_min: int, k_max: int, ratio: float) -> list[int]:
  if ratio <= 1:
    return list(range(k_min, k_max + 1))
  ks = [k_min]
  while (k := max(round(ks[-1] * ratio), ks[-1] + 1)) <= k_max:
    ks.append(k)
  return ks


def holes(curve: dict[int, float], threshold: float = 0.9) -> tuple[int | None, list[int]]:
  ks = sorted(curve)
  first_fail = next((k for k in ks if curve[k] < threshold), None)
  last_pass = max((k for k in ks if curve[k] >= threshold), default=None)
  return first_fail, [k for k in ks if curve[k] < threshold and last_pass is not None and k < last_pass]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("runs", nargs="+", type=Path)
  ap.add_argument("--k-min", type=int, default=1)
  ap.add_argument("--k-max", type=int, default=64)
  ap.add_argument("--ratio", type=float, default=0.0)  # > 1: geometric k steps (for long CoT ranges)
  ap.add_argument("--n", type=int, default=2048)
  ap.add_argument("--fmt", default="")  # override the run's own format (e.g. score a CoT model as direct)
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/probe"))
  ap.add_argument("--seed", type=int, default=20261128)
  args = ap.parse_args()
  device = get_device()
  args.out.mkdir(parents=True, exist_ok=True)
  ks = k_range(args.k_min, args.k_max, args.ratio)
  for run in args.runs:
    cfg = json.loads((run / "config.json").read_text())
    group, fmt = get_group(cfg["group"]), args.fmt or cfg["fmt"]
    fmt = "direct" if fmt == "dense" else fmt  # dense is scored at SEP like direct
    model = load_model(run / "model.pt", device)
    curve = {}
    for k in ks:
      rng = np.random.default_rng([args.seed, k])  # paired across runs of a group
      with torch.no_grad():
        bs = kv_batch(256, seq_len(fmt, k), model)  # long CoT (k up to 2048) in memory-bounded batches
        curve[k] = round(accuracy_at_k(model, group, fmt, k, args.n, rng, device, batch_size=bs), 4)
    first_fail, hole_ks = holes(curve)
    row = {"run": str(run), "fmt": fmt, "n": args.n, "first_k_below_0.9": first_fail, "holes": hole_ks, "acc": curve}
    print(f"{run.name} first<0.9={first_fail} holes={hole_ks}", flush=True)
    (args.out / f"{run.name}.json").write_text(json.dumps(row, indent=1))


if __name__ == "__main__":
  main()
