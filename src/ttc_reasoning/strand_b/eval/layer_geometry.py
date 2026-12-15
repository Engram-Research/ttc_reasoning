"""Layer geometry of trained models (eval only): how much each layer changes the residual stream.

Per layer l = 1..L, on A5 words of length k in the direct format, at the read-out position:
  ang(l)   = arccos(cos(h_{l-1}, h_l)) / pi          (angular distance, Sun et al. 2025)
  ratio(l) = |h_l - h_{l-1}| / |h_{l-1}|            (relative update)
  norm(l)  = |h_l| / sqrt(d)
h_0 is the block-stack input (embedding). The same two quantities are also averaged over all positions.
Threshold-free summary: the participation ratio of the per-layer updates,
  eff = (sum_l ratio_l)^2 / sum_l ratio_l^2,
is the number of layers that carry the updates (L if all equal, 1 if one layer does everything).

Tests (Curse-of-Depth reading, literature.md 2.5):
  - A5 L24 at 1x patience (k* 24) vs. 4x (k* >= 128): idle deep layers in the stuck seeds?
  - Pythia-410M base checkpoints step0 .. step143000 (--base) and their fine-tunes: does deep-layer
    activity fall with pretraining, where E4's k* falls (step1000 -> step8000)?
  - stitching tolerance (runs_master.md, Stitching) against the update ratio of the repeated window.

  python -m ttc_reasoning.strand_b.eval.layer_geometry RUN_DIR [...] [--base] --out runs/strand_b/layer_geometry
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.common.device import get_device
from ttc_reasoning.strand_b.models.pretrained import PretrainedLM, load_model
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, encode


def hidden_states(model, ids: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
  """[h_0, ..., h_L] (each b x t x d, before the final norm) and the logits."""
  if isinstance(model, PretrainedLM):
    hs = []

    def pre(_m, args, kwargs):
      hs.append(kwargs["hidden_states"] if "hidden_states" in kwargs else args[0])

    def post(_m, _args, out):
      hs.append(out[0] if isinstance(out, tuple) else out)

    hooks = [model.body.layers[0].register_forward_pre_hook(pre, with_kwargs=True)]
    hooks += [layer.register_forward_hook(post) for layer in model.body.layers]
    try:
      logits = model(ids)
    finally:
      for h in hooks:
        h.remove()
    return [h.float() for h in hs], logits
  logits, hidden = model(ids, return_hidden=True)
  return [model.embed(ids)] + hidden, logits


@torch.no_grad()
def geometry(model, group, k: int, n: int, rng: np.random.Generator, device, bs: int = 128) -> dict:
  vocab = Vocab(group.order)
  acc, rows = 0, []
  for start in range(0, n, bs):
    words = rng.integers(0, group.order, size=(min(bs, n - start), k))
    answers = torch.tensor(np.array([group.prefix_products(w)[-1] for w in words]), device=device)
    ids = torch.tensor([encode(w, group, "direct", vocab)[0] for w in words], device=device)[:, :-2]
    hs, logits = hidden_states(model, ids)
    acc += (logits[:, -1, : group.order].argmax(-1) == answers).sum().item()
    h = torch.stack(hs)  # (L+1) x b x t x d
    prev, cur = h[:-1], h[1:]
    cos = torch.cosine_similarity(prev, cur, dim=-1).clamp(-1, 1)
    ang = torch.arccos(cos) / np.pi
    ratio = (cur - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-12)
    norm = h.norm(dim=-1) / h.shape[-1] ** 0.5
    rows.append({
      "ang": ang[:, :, -1].sum(1),
      "ratio": ratio[:, :, -1].sum(1),
      "norm": norm[:, :, -1].sum(1),
      "ang_all": ang.mean(2).sum(1),
      "ratio_all": ratio.mean(2).sum(1),
    })
  out = {key: (sum(r[key] for r in rows) / n).cpu().tolist() for key in rows[0]}
  r = np.array(out["ratio"])
  out["eff_layers"] = float(r.sum() ** 2 / (r**2).sum())
  out["acc"] = acc / n
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("runs", nargs="+", type=Path)
  ap.add_argument("--ks", type=int, nargs="+", default=[8, 24])
  ap.add_argument("--n", type=int, default=256)
  ap.add_argument("--base", action="store_true", help="Tier P: probe the base checkpoint the run started from")
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/layer_geometry"))
  ap.add_argument("--seed", type=int, default=20261129)
  args = ap.parse_args()
  device = get_device()
  args.out.mkdir(parents=True, exist_ok=True)
  for run in args.runs:
    tag = f"{run.parent.name}__{run.name}" + ("__base" if args.base else "")
    dst = args.out / f"{tag}.json"
    if dst.exists() or not (run / "model.pt").exists():
      continue
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("n_unique"):
      continue  # looped models: see fixed_point.py
    group = get_group(cfg["group"])
    if args.base:
      meta = torch.load(run / "model.pt", map_location="cpu", weights_only=False).get("hf")
      if meta is None or meta["init"] != "pretrained":
        continue
      model = PretrainedLM(meta["name"], meta["vocab_size"], init="pretrained", revision=meta.get("revision", ""))
      model = model.to(device)
    else:
      model = load_model(run / "model.pt", device)
    model.eval()
    res = {"run": str(run), "base": args.base, "by_k": {}}
    for k in args.ks:
      res["by_k"][str(k)] = g = geometry(model, group, k, args.n, np.random.default_rng(args.seed + k), device)
      print(tag, f"k={k} acc={g['acc']:.3f} eff={g['eff_layers']:.1f}/{len(g['ratio'])}", flush=True)
    dst.write_text(json.dumps(res))
    del model
    if device.type == "mps":
      torch.mps.empty_cache()


if __name__ == "__main__":
  main()
