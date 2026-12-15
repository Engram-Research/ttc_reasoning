"""Geometry of the group-state representation against residual width d (eval only).

Tests the paper's reading of the width cliff (d_crit ~ 0.75 |G|): gradient descent stores the |G|
states as near-orthogonal directions in R^d (effective rank ~ min(|G| - 1, d)) rather than as a
compact matrix representation (span of rho(g) has dimension d_rep^2 = 9 / 16 / 36 for A5 / S5 / PSL27).

Per model, on fresh direct-format words of length k, at the read-out position (SEP):
  - class means mu_y of the hidden state per true answer y, centred over classes, at every layer
    (block outputs; "final" is after ln_f, which is what the head reads);
  - pr      = participation ratio of the class-mean covariance spectrum, (sum l)^2 / sum l^2;
  - dims90  = number of principal directions that hold 90% of the class-mean variance;
  - cos_abs = mean |cos| between distinct centred class means; cos_max = max |cos|;
  - r2      = share of the total hidden-state variance explained by the class means.
Weights: the same statistics for the |G| input-embedding rows and the |G| output-head rows.
Reference values: welch = sqrt((N - d) / (d (N - 1))) is the smallest possible max |cos| of N unit
vectors in R^d (0 if N <= d); rand_cos = sqrt(2 / (pi d)) is the mean |cos| of random directions.

  python -m ttc_reasoning.strand_b.eval.state_geometry RUN_DIR [...] --out runs/strand_b/state_geometry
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


def spectrum_stats(x: np.ndarray) -> dict:
  """x: N x d (one row per class / token). Rows are centred over N before the statistics."""
  x = x - x.mean(0, keepdims=True)
  lam = np.clip(np.linalg.eigvalsh(np.cov(x, rowvar=False)), 0, None)[::-1]
  pr = float(lam.sum() ** 2 / (lam**2).sum()) if lam.sum() > 0 else 0.0
  dims90 = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.9) + 1)
  u = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
  c = np.abs(u @ u.T)[~np.eye(len(x), dtype=bool)]
  return {"pr": pr, "dims90": dims90, "cos_abs": float(c.mean()), "cos_max": float(c.max())}


def conj_classes(group) -> np.ndarray:
  """Conjugacy-class id per element."""
  G, t = group.order, group.table
  inv = np.array([int(np.where(t[a] == group.identity)[0][0]) for a in range(G)])
  # class label = smallest id among the conjugates g^-1 a g
  cls = np.array([t[t[inv, a], np.arange(G)].min() for a in range(G)])
  return np.unique(cls, return_inverse=True)[1], inv


def rep_tests(mu: np.ndarray, group, rng: np.random.Generator) -> dict:
  """mu: |G| x d class means (row = element id), centred here.

  cls_r2: share of the variance of the Gram matrix <mu_g, mu_h> explained by the conjugacy class of
    g^-1 h (1 for an orthogonal representation, ~0 for an arbitrary code).
  equiv_r2: for each x, least-squares linear map R_x with mu_{g x} ~ R_x mu_g in the top-r principal
    subspace (r = dims for 99% variance), mean R^2 over x; equiv_r2_shuf is the same fit after a random
    relabelling of the rows (what linearity gives for free at this r and |G|). Only informative when
    r is well below |G| - 1.
  """
  G, t = group.order, group.table
  cls, inv = conj_classes(group)
  x = mu - mu.mean(0, keepdims=True)
  gram = x @ x.T
  u = cls[t[inv[:, None], np.arange(G)[None, :]]]  # class of g^-1 h
  means = np.bincount(u.ravel(), gram.ravel()) / np.bincount(u.ravel())
  cls_r2 = 1 - ((gram - means[u]) ** 2).sum() / ((gram - gram.mean()) ** 2).sum()
  w, v = np.linalg.eigh(np.cov(x, rowvar=False))
  w, v = w[::-1], v[:, ::-1]
  r = int(np.searchsorted(np.cumsum(w) / w.sum(), 0.99) + 1)
  z = x @ v[:, :r]

  def eq(z):
    r2 = []
    for xe in range(G):
      tgt = z[t[:, xe]]
      sol = np.linalg.lstsq(z, tgt, rcond=None)[0]
      r2.append(1 - ((tgt - z @ sol) ** 2).sum() / ((tgt - tgt.mean(0)) ** 2).sum())
    return float(np.mean(r2))

  return {"cls_r2": float(cls_r2), "r99": r, "equiv_r2": eq(z), "equiv_r2_shuf": eq(z[rng.permutation(G)]),
          "char": {int(c): float(m) for c, m in enumerate(means / means.max())}}


@torch.no_grad()
def probe(model, group, k: int, n: int, rng: np.random.Generator, device, bs: int = 512) -> dict:
  vocab, G = Vocab(group.order), group.order
  layers = None  # per layer: list of (hidden at SEP) batches
  ys, acc = [], 0
  for start in range(0, n, bs):
    words = rng.integers(0, G, size=(min(bs, n - start), k))
    y = np.array([group.prefix_products(w)[-1] for w in words])
    ids = torch.tensor([encode(w, group, "direct", vocab)[0] for w in words], device=device)[:, :-2]
    logits, hidden = model(ids, return_hidden=True)
    acc += (logits[:, -1, :G].argmax(-1).cpu().numpy() == y).sum()
    hs = [h[:, -1] for h in hidden] + [model.ln_f(hidden[-1][:, -1])]
    if layers is None:
      layers = [[] for _ in hs]
    for buf, h in zip(layers, hs):
      buf.append(h.float().cpu().numpy())
    ys.append(y)
  y = np.concatenate(ys)
  present = np.unique(y)
  out = {"acc": float(acc / n), "classes_seen": int(len(present)), "by_layer": []}
  for i, buf in enumerate(layers):
    h = np.concatenate(buf)
    mu = np.stack([h[y == c].mean(0) for c in present])
    s = spectrum_stats(mu)
    if i == len(layers) - 1 and len(present) == G:
      s["rep"] = rep_tests(mu, group, np.random.default_rng(0))
    tot = ((h - h.mean(0)) ** 2).sum()
    s["r2"] = float(((mu[np.searchsorted(present, y)] - h.mean(0)) ** 2).sum() / tot) if tot > 0 else 0.0
    out["by_layer"].append(s)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("runs", nargs="+", type=Path)
  ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
  ap.add_argument("--n", type=int, default=8192)
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/state_geometry"))
  ap.add_argument("--seed", type=int, default=20261209)
  args = ap.parse_args()
  device = get_device()
  args.out.mkdir(parents=True, exist_ok=True)
  for run in args.runs:
    dst = args.out / f"{run.parent.name}__{run.name}.json"
    if dst.exists() or not (run / "model.pt").exists():
      continue
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("n_unique") or cfg.get("format", cfg.get("fmt", "direct")) != "direct":
      continue
    group = get_group(cfg["group"])
    model = load_model(run / "model.pt", device).eval()
    G, d = group.order, model.cfg.d_model
    res = {
      "run": str(run), "group": cfg["group"], "G": G, "d": d,
      "welch": float(np.sqrt(max(G - d, 0) / (d * (G - 1)))), "rand_cos": float(np.sqrt(2 / (np.pi * d))),
      "embed": spectrum_stats(model.embed.weight[:G].detach().float().cpu().numpy()),
      "head": spectrum_stats(model.head.weight[:G].detach().float().cpu().numpy()),
      "head_rep": rep_tests(model.head.weight[:G].detach().float().cpu().numpy(), group, np.random.default_rng(0)),
      "by_k": {},
    }
    for k in args.ks:
      res["by_k"][str(k)] = probe(model, group, k, args.n, np.random.default_rng(args.seed + k), device)
    f = res["by_k"][str(args.ks[0])]["by_layer"][-1]
    print(run.name, f"d={d} head pr={res['head']['pr']:.1f} k{args.ks[0]} final pr={f['pr']:.1f} cos={f['cos_abs']:.3f}", flush=True)
    dst.write_text(json.dumps(res))
    del model
    if device.type == "mps":
      torch.mps.empty_cache()


if __name__ == "__main__":
  main()
