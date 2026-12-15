"""Inference only: score saved model.pt files locally. No training; run it on a laptop after pulling the runs.

  python -m ttc_reasoning.strand_b.eval.format_infer                              # all b3_* families
  python -m ttc_reasoning.strand_b.eval.format_infer --glob "b1_main/A5_*_L8_*"   # any Tier X family
Writes runs/strand_b/format_infer/<family>__<cell>.json (finished files are skipped). A `both` model is scored in its
direct and its trace mode on the same words: the weights are fixed, so the difference is the effect of the trace at
inference. Every other model is scored in the format it was trained on.
"""

import argparse
import json
import time

import numpy as np
import torch

from ttc_reasoning.common.device import get_device
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, k_star
from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.train.both import MODES


def score(cell, ks: list[int], n: int, device, seed: int) -> dict:
  cfg = json.loads((cell / "config.json").read_text())
  ck = torch.load(cell / "model.pt", map_location="cpu", weights_only=False)
  model = Transformer(ModelConfig(**ck["model_cfg"]))
  model.load_state_dict(ck["state_dict"])
  model = model.to(device).eval()
  out = {}
  for fmt in MODES if cfg["fmt"] == "both" else (cfg["fmt"],):
    # one generator per length, so every format and model of a group is scored on the same words
    acc = {k: accuracy_at_k(model, get_group(cfg["group"]), fmt, k, n, np.random.default_rng([seed, k]), device) for k in ks}
    out[fmt] = {"acc": acc, "k_star": k_star(acc)}
  return {"group": cfg["group"], "n_layers": cfg["n_layers"], "pos": cfg["pos"], "seed": cfg["seed"], "fmt": cfg["fmt"],
          "n": n, "modes": out}


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--glob", nargs="+", default=["b3_formats/*", "b3_both/*", "b3_direct8k/*", "b3_formats_p4/*", "b3_both_p4/*"])
  ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
  ap.add_argument("--n", type=int, default=2048)
  ap.add_argument("--seed", type=int, default=777_777)  # not a seed used in training or in the final eval
  ap.add_argument("--device", default=None)
  args = ap.parse_args()
  device = get_device(args.device)
  out_dir = RUNS_DIR / "strand_b" / "format_infer"
  out_dir.mkdir(parents=True, exist_ok=True)
  for cell in sorted(c for g in args.glob for c in (RUNS_DIR / "strand_b").glob(g) if (c / "model.pt").exists()):
    dst = out_dir / f"{cell.parent.name}__{cell.name}.json"
    if not dst.exists():
      t = time.time()
      res = score(cell, args.ks, args.n, device, args.seed)
      dst.write_text(json.dumps({**res, "eval_s": round(time.time() - t, 1)}, indent=2))
    r = json.loads(dst.read_text())
    print(cell.name, {m: v["k_star"] for m, v in r["modes"].items()}, f"{r['eval_s']} s", flush=True)


if __name__ == "__main__":
  main()
