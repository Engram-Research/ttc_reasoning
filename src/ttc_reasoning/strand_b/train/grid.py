"""Run a grid of B1 cells from a YAML file. Resumable: cells with a final.json are skipped.

The YAML has a `base` mapping (TrainConfig fields) and either a `grid` mapping of field -> list of
values, or `grids`, a list of such mappings whose cells are concatenated (for arms with different
factor levels). `trainer: dint` runs D-int cells (DIntConfig) instead of the B1 trainer; `trainer: extrap` runs B5
extrapolation cells (ExtrapConfig, tasks T3/T4/T6). Cells are ordered by seed, so a full seed-0 replicate finishes before seed 1 starts.
Cells run sequentially, so the job can be stopped at any point and restarted; an interrupted cell
resumes from its checkpoint (train/runtime.py).

Several workers may run the same YAML on one machine (scripts/remote/run_queue.sh): each cell is claimed
with an exclusive lock file (`.lock` in the cell directory), so no cell runs twice. A crashed cell is
logged to `failed.json` and the worker moves on; a D-int cell whose CoT parent does not exist yet is
deferred and retried after the other cells.

  python -m ttc_reasoning.strand_b.train.grid configs/strand_b/b1_pilot.yaml
"""

import argparse
import itertools
import json
import os
import socket
import time
import traceback
from dataclasses import replace

import yaml

from ttc_reasoning.common.device import environment, get_device
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.train import blend, both, dint, extrap_trainer, trainer

TRAINERS = {
  "b1": (trainer.TrainConfig, trainer.train),
  "dint": (dint.DIntConfig, dint.train),
  "extrap": (extrap_trainer.ExtrapConfig, extrap_trainer.train),  # B5 (B-C6 a, c): tasks/extrap.py
  "both": (both.BothConfig, both.train),  # one model, direct and think_echo modes: train/both.py
  "blend": (blend.BlendConfig, blend.train),  # 5090 multi-group suite: train/blend.py
}


def cells(spec: dict) -> list:
  base = TRAINERS[spec.get("trainer", "b1")][0](**spec.get("base", {}))
  out = []
  for grid in spec.get("grids", [spec.get("grid", {})]):
    keys = list(grid)
    out += [replace(base, **dict(zip(keys, vals))) for vals in itertools.product(*(grid[k] for k in keys))]
  return sorted(out, key=lambda c: c.seed)  # stable: keeps grid order within a seed


def claim(cell_dir) -> bool:
  cell_dir.mkdir(parents=True, exist_ok=True)
  try:
    fd = os.open(cell_dir / ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
  except FileExistsError:
    return False
  os.write(fd, json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "t": time.time()}).encode())
  os.close(fd)
  return True


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("config")
  ap.add_argument("--device", default=None)
  ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--fail-fast", action="store_true")
  args = ap.parse_args()

  spec = yaml.safe_load(open(args.config))
  root = RUNS_DIR / "strand_b" / spec.get("experiment", "b1")
  todo = [c for c in cells(spec) if not (root / c.name() / "final.json").exists()]
  print(f"{len(todo)} cells to run under {root}")
  if args.dry_run:
    for c in todo:
      print(c.name())
    return
  device = get_device(args.device)
  env = environment(device)
  train = TRAINERS[spec.get("trainer", "b1")][1]
  failed = 0
  while todo:
    deferred = []
    for i, c in enumerate(todo, 1):
      cell_dir = root / c.name()
      if (cell_dir / "final.json").exists() or not claim(cell_dir):
        continue
      print(f"[{i}/{len(todo)}] {c.name()}", flush=True)
      # provenance: one line per start or resume of this cell (eval/provenance.py reads it)
      with (cell_dir / "env.jsonl").open("a") as fh:
        rec = {**env, "seed": c.seed, "resume": (cell_dir / "ckpt.pt").exists(), "config": args.config}
        fh.write(json.dumps(rec) + "\n")
      try:
        final = train(c, device=device, out_dir=cell_dir)
        print(json.dumps({"name": final["name"], "k_star": final["k_star"], "acc": final["acc"]}), flush=True)
      except (dint.MissingParent, blend.MissingParent) as e:
        print(f"deferred (parent missing: {e})", flush=True)
        deferred.append(c)
      except Exception:
        if args.fail_fast:
          raise
        failed += 1
        (cell_dir / "failed.json").write_text(json.dumps({"t": time.time(), "error": traceback.format_exc()}))
        print(f"FAILED {c.name()}\n{traceback.format_exc()}", flush=True)
      finally:
        (cell_dir / ".lock").unlink(missing_ok=True)
    if len(deferred) == len(todo) or not deferred:
      if deferred:
        print(f"{len(deferred)} cells still waiting for parents: " + ", ".join(c.name() for c in deferred))
      break
    todo = deferred
  raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
  main()
