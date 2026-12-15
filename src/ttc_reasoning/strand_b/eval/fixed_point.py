"""Fixed-point probe of looped models (b1_loop): do extra loops converge, drift or diverge?

Extra loops at eval time lower k* in b1_loop (eval_loop_mults). Either the iteration settles on a fixed point
that is not the answer, or it moves away from the trained state. This runs one forward pass to `--max-mult`
times the trained number of loops and records, after every loop j at the read-out position (the one that
predicts the answer, as in kstar.accuracy_at_k):
  step_j = |h_{j+1} - h_j| / |h_j|   (relative change; -> 0 at a fixed point)
  turn_j = 1 - cos(ln_f(h_j), ln_f(h_{j+1}))   (change in what the head reads; step alone shrinks as |h| grows, and
           with `inject` |h| grows every loop)
  norm_j = |h_j| / sqrt(d_model)
  acc_j  = accuracy when the answer is read after j loops
Reading the answer after j loops is exactly the model run with depth j * n_unique, since loops are applied
in sequence, so one pass gives every loop count. Same samples for every run (paired).

  python -m ttc_reasoning.strand_b.eval.fixed_point runs/strand_b/b1_loop/*/ --out runs/strand_b/fixed_point
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.common.device import get_device
from ttc_reasoning.strand_b.models.pretrained import load_model
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, encode


@torch.no_grad()
def loop_trace(model, group, k: int, n: int, max_loops: int, rng: np.random.Generator, device, bs: int = 256):
  """Per loop j = 1..max_loops: mean relative step, turn, state norm and accuracy at the read-out position."""
  cfg, nb = model.cfg, len(model.blocks)
  rope = (model.rope_cos, model.rope_sin) if cfg.pos == "rope" else None
  vocab = Vocab(group.order)
  step, turn, norm, hits = (np.zeros(max_loops) for _ in range(4))
  for start in range(0, n, bs):
    words = rng.integers(0, group.order, size=(min(bs, n - start), k))
    answers = torch.tensor(np.array([group.prefix_products(w)[-1] for w in words]), device=device)
    ids = torch.tensor([encode(w, group, "direct", vocab)[0] for w in words], device=device)[:, :-2]
    x = e = model.embed(ids)
    prev = None
    for j in range(max_loops):
      if cfg.inject and j:
        x = x + e
      for blk in model.blocks:
        x = blk(x, rope)
      h = x[:, -1]
      z = model.ln_f(h)
      norm[j] += (h.norm(dim=-1) / cfg.d_model**0.5).sum().item()
      if prev is not None:
        step[j - 1] += ((h - prev).norm(dim=-1) / prev.norm(dim=-1)).sum().item()
        turn[j - 1] += (1 - torch.cosine_similarity(z, prev_z, dim=-1)).sum().item()
      hits[j] += (model.head(z)[:, : group.order].argmax(-1) == answers).sum().item()
      prev, prev_z = h, z
  return step[:-1] / n, turn[:-1] / n, norm / n, hits / n


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("runs", nargs="+", type=Path)
  ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64, 128])
  ap.add_argument("--max-mult", type=int, default=8)  # loops run up to this multiple of the trained count
  ap.add_argument("--n", type=int, default=512)
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/fixed_point"))
  ap.add_argument("--seed", type=int, default=20261130)
  args = ap.parse_args()
  device = get_device()
  args.out.mkdir(parents=True, exist_ok=True)
  for run in args.runs:
    cfg = json.loads((run / "config.json").read_text())
    if not cfg.get("n_unique"):
      continue
    group = get_group(cfg["group"])
    model = load_model(run / "model.pt", device).eval()
    trained = cfg["n_layers"] // cfg["n_unique"]
    max_loops = trained * args.max_mult
    rows = {}
    for k in args.ks:
      rng = np.random.default_rng([args.seed, k])
      step, turn, norm, acc = loop_trace(model, group, k, args.n, max_loops, rng, device)
      rows[k] = {"step": step.round(5).tolist(), "turn": turn.round(6).tolist(), "norm": norm.round(4).tolist(), "acc": acc.round(4).tolist()}
      t = trained - 1
      print(
        f"{run.name} k={k} acc@1x={acc[t]:.3f} @2x={acc[min(2 * trained, max_loops) - 1]:.3f} "
        f"@{args.max_mult}x={acc[-1]:.3f} step@1x={step[t]:.4f} step@end={step[-1]:.4f} turn@1x={turn[t]:.2e} turn@end={turn[-1]:.2e} "
        f"norm 1x->end {norm[t]:.2f}->{norm[-1]:.2f}",
        flush=True,
      )
    row = {"run": str(run), "trained_loops": trained, "n_unique": cfg["n_unique"], "inject": cfg.get("inject", False)}
    (args.out / f"{run.name}.json").write_text(json.dumps({**row, "n": args.n, "by_k": rows}, indent=1))


if __name__ == "__main__":
  main()
