"""B-C6(b), length extrapolation (N2): accuracy of saved Tier X models beyond the longest length they trained on.

Training lengths are uniform over [1, k_cur], so the longest trained length K is the run's final curriculum
stage (`k_cur_final`), not k_train_max; for D-int cells `k_cur_final` is the number of removed steps, the longest
length trained in the pure direct format. Each model is scored in its own format at K and at 1.25, 1.5 and 2x K
(n words per k, the same words for every run of a group, so differences are paired). OOD retention is
acc(f K) / acc(K) (strand_b_proposal.md section 6, metrics). The prediction from Liu et al. is that direct
models on S4/Z60 (shortcut-capable) fall off at 1.5-2x K while CoT and looped models do not.

RoPE tables are built for the trained length only (models/transformer.py, ModelConfig.max_len), so the model
is rebuilt with a longer table; RoPE has no learned positions, so this is the same function, extended.
Long CoT is costly (3k + 3 tokens per cot_echo word), so ks above --k-cap are skipped and recorded.

  python -m ttc_reasoning.strand_b.eval.length_extrap runs/strand_b/b1_main --out runs/strand_b/bc6b_length
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.common.device import get_device
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, kv_batch
from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.train.trainer import seq_len

FACTORS = (1.0, 1.25, 1.5, 2.0)


def load_extended(path: Path, max_len: int, device) -> Transformer:
  ckpt = torch.load(path, map_location=device, weights_only=False)
  cfg = ModelConfig(**ckpt["model_cfg"])
  model = Transformer(replace(cfg, max_len=max(cfg.max_len, max_len)))
  model.load_state_dict(ckpt["state_dict"])
  return model.to(device)


def run_dirs(roots: list[Path]) -> list[Path]:
  """Tier X cells with a saved model (Tier P configs carry `pretrained`; D-int cells score as direct)."""
  out = []
  for root in roots:
    for f in sorted(root.glob("*/final.json")) if not (root / "final.json").exists() else [root / "final.json"]:
      d = f.parent
      if not (d / "model.pt").exists() or not (d / "config.json").exists():
        continue
      cfg = json.loads((d / "config.json").read_text())
      if cfg.get("pretrained") or "fmt" not in cfg and "parent_fmt" not in cfg:
        continue
      out.append(d)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("roots", nargs="+", type=Path)  # experiment directories or single run directories
  ap.add_argument("--n", type=int, default=512)
  ap.add_argument("--k-cap", type=int, default=2048)
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/bc6b_length"))
  ap.add_argument("--seed", type=int, default=20261129)
  args = ap.parse_args()
  device = get_device()
  args.out.mkdir(parents=True, exist_ok=True)
  for run in run_dirs(args.roots):
    out_f = args.out / f"{run.parent.name}__{run.name}.json"
    if out_f.exists():
      continue
    cfg, final = json.loads((run / "config.json").read_text()), json.loads((run / "final.json").read_text())
    fmt = cfg.get("fmt", "direct")
    if "parent_fmt" in cfg or fmt == "dense":  # D-int and dense models answer at SEP
      fmt = "direct"
    K = int(final.get("k_cur_final") or cfg.get("k_train_max"))
    ks = sorted({max(1, round(K * f)) for f in FACTORS})
    skipped = [k for k in ks if k > args.k_cap]
    ks = [k for k in ks if k <= args.k_cap]
    group = get_group(cfg["group"])
    try:
      model = load_extended(run / "model.pt", seq_len(fmt, max(ks)) + 8, device)
    except (KeyError, RuntimeError, TypeError) as e:  # pre-format checkpoints (b1_pilot)
      print(f"{run} skipped: {type(e).__name__}", flush=True)
      continue
    if cfg.get("n_unique"):
      model.depth = cfg["n_layers"]
    acc = {}
    for k in ks:
      rng = np.random.default_rng([args.seed, k])  # paired across runs of a group
      n = args.n if k <= 512 or fmt == "direct" else max(128, args.n // 4)
      with torch.no_grad():
        bs = kv_batch(256 if k <= 512 else 64, seq_len(fmt, k), model)
        acc[k] = round(accuracy_at_k(model, group, fmt, k, n, rng, device, batch_size=bs), 4)
    base = acc.get(K) or None
    row = {
      "run": str(run),
      "group": cfg["group"],
      "fmt": fmt,
      "pos": cfg.get("pos"),
      "n_layers": cfg.get("n_layers"),
      "k_star": final.get("k_star"),
      "K_train": K,
      "acc": acc,
      "retention": {k: round(a / base, 4) for k, a in acc.items() if base} if base else None,
      "skipped_ks": skipped,
    }
    print(f"{run.parent.name}/{run.name} K={K} {acc}", flush=True)
    out_f.write_text(json.dumps(row, indent=1))
    del model
    if device.type == "mps":
      torch.mps.empty_cache()


if __name__ == "__main__":
  main()
