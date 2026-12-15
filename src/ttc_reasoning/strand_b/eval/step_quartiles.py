"""Teacher-forced per-step accuracy of a CoT model by quarter of the chain, at chosen word lengths.

Same words as eval/probe.py (seed [20261128, k]), so a hole seen there is dissected on the words that showed it.

  python -m ttc_reasoning.strand_b.eval.step_quartiles RUN_DIR [...] --ks 9 12 17 60 --out runs/strand_b/probe_quartiles
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.strand_b.eval.kstar import _words
from ttc_reasoning.strand_b.models.pretrained import load_model
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, encode


@torch.no_grad()
def step_hits(model, group, fmt: str, k: int, n: int, seed: int, device) -> np.ndarray:
  """Accuracy of each state token s_1..s_k, given the true prefix."""
  words = _words(group, k, n, np.random.default_rng([seed, k]))
  ids = torch.tensor([encode(w, group, fmt, Vocab(group.order))[0] for w in words], device=device)
  pos = torch.arange(k + 2, 2 * k + 2) if fmt == "cot" else torch.arange(k + 3, 3 * k + 2, 2)
  hits = torch.zeros(k)
  for i in range(0, n, 128):
    pred = model(ids[i : i + 128, :-1])[:, :, : group.order].argmax(-1)
    hits += (pred[:, pos - 1] == ids[i : i + 128][:, pos]).float().sum(0).cpu()
  return (hits / n).numpy()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("runs", nargs="+", type=Path)
  ap.add_argument("--ks", nargs="+", type=int, default=[9, 12, 17, 60])
  ap.add_argument("--n", type=int, default=512)
  ap.add_argument("--seed", type=int, default=20261128)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/probe_quartiles"))
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for run in args.runs:
    cfg = json.loads((run / "config.json").read_text())
    model = load_model(run / "model.pt", torch.device(args.device)).eval()
    by_k = {}
    for k in args.ks:
      h = step_hits(model, get_group(cfg["group"]), cfg["fmt"], k, args.n, args.seed, args.device)
      by_k[k] = {"quartiles": [round(float(q.mean()), 4) for q in np.array_split(h, 4)], "mean": round(float(h.mean()), 4),
                 "steps": [round(float(x), 4) for x in h]}
      print(run.name, k, by_k[k]["quartiles"], by_k[k]["mean"])
    out = {"run": str(run), "fmt": cfg["fmt"], "n": args.n, "seed": args.seed, "by_k": by_k}
    (args.out / f"{run.name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
  main()
