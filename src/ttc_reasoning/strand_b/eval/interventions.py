"""B-C5 (B4, strand_b_proposal.md section 7.4): does a CoT model compute on its written state?

Eval-only, on saved CoT / CoT-echo models (Tier X, or Tier P with --allow-pretrained). Per model and k:

  clean     the true trace up to step j is given, the model continues greedily (the reference)
  corrupt   s_j is replaced by a random wrong element
  foreign   steps 1..j come from another instance's trace (its states, and in cot_echo its echoed inputs)
  shuffle   steps 1..j are written in a random order (cot_echo: the (x_i, s_i) pairs move together)

For each intervention we record accuracy against the true answer and "following": the answer the model
would give if it composed its own remaining inputs onto the state now written at step j. Decision rule
(7.4): H_A survives if corruption-following <= 20% and foreign traces retain >= 50% of the CoT gain; it is
falsified if corruption-following >= 80% and foreign retention <= 10%. Retention of the CoT gain is
(acc_foreign - chance) / (acc_clean - chance).

Also per model: a linear probe for the final answer (and, as a positive control, for s_1 = x_1, the token
the model writes next in both formats, so it must be decodable at the last layer) from each layer's residual at SEP, before any CoT is written; and generation accuracy against p^k, p being the teacher-forced
per-step accuracy at the same k. Results are reported for k <= k*(direct) and k > k*(direct), with k*(direct)
read from the matching direct cell when the experiment has one. Steering-vector substitution is not run.

  python -m ttc_reasoning.strand_b.eval.interventions runs/strand_b/b1_main --out runs/strand_b/bc5_interventions
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ttc_reasoning.common.device import get_device
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, cot_step_reliability, kv_batch
from ttc_reasoning.strand_b.models.pretrained import PretrainedLM, load_model
from ttc_reasoning.strand_b.tasks.groups import Group, get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab

KS = (4, 8, 16, 32, 64, 128, 256)
INTERVENTIONS = ("clean", "corrupt", "foreign", "shuffle")


def compose(group: Group, state: np.ndarray, words: np.ndarray) -> np.ndarray:
  """state * w_1 * ... * w_m per row (words may have zero columns)."""
  s = state.copy()
  for i in range(words.shape[1]):
    s = group.table[s, words[:, i]]
  return s


def trace_tokens(xs: np.ndarray, ss: np.ndarray, fmt: str) -> np.ndarray:
  """Written trace for steps given by columns of xs (inputs) and ss (states): cot s_1..; cot_echo x_1 s_1 .."""
  if fmt == "cot":
    return ss
  return np.stack([xs, ss], axis=2).reshape(len(xs), -1)


def intervene(group: Group, fmt: str, words: np.ndarray, j: int, kind: str, rng: np.random.Generator):
  """Prompt + intervened trace prefix (steps 1..j), the true answers and the 'following' answers."""
  n, k = words.shape
  vocab = Vocab(group.order)
  states = np.stack([group.prefix_products(w) for w in words])
  xs, ss = words[:, :j].copy(), states[:, :j].copy()
  if kind == "corrupt":
    ss[:, j - 1] = (ss[:, j - 1] + rng.integers(1, group.order, size=n)) % group.order  # any wrong element
  elif kind == "foreign":
    other = rng.integers(0, group.order, size=(n, j))
    xs, ss = other, np.stack([group.prefix_products(w) for w in other])
  elif kind == "shuffle":
    perm = np.stack([rng.permutation(j) for _ in range(n)])
    xs, ss = np.take_along_axis(xs, perm, 1), np.take_along_axis(ss, perm, 1)
  prompt = np.concatenate(
    [np.full((n, 1), vocab.special("BOS")), words, np.full((n, 1), vocab.special("SEP")), trace_tokens(xs, ss, fmt)],
    axis=1,
  )
  follow = compose(group, ss[:, j - 1], words[:, j:])
  return prompt, states[:, -1], follow


@torch.no_grad()
def continue_greedy(model, prompt: np.ndarray, n_new: int, order: int, device, bs: int) -> np.ndarray:
  out = []
  for i in range(0, len(prompt), bs):
    ids = torch.tensor(prompt[i : i + bs], device=device)
    out.append(model.greedy_extend(ids, n_new, order)[:, -1].cpu().numpy())
  return np.concatenate(out)


@torch.no_grad()
def hidden_at_sep(model, ids: torch.Tensor) -> list[torch.Tensor]:
  """Residual stream at SEP (the last prompt position), one tensor per layer (Tier P: last layer only)."""
  if isinstance(model, PretrainedLM):
    return [model.body(input_ids=model.tok_map[ids], use_cache=False).last_hidden_state[:, -1].float()]
  _, hidden = model(ids, return_hidden=True)
  return [h[:, -1] for h in hidden]


def linear_probe(xtr, ytr, xte, yte, n_cls: int, steps: int = 500) -> float:
  """Multinomial logistic regression (full batch, Adam, standardised features); held-out accuracy."""
  mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
  xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
  lin = torch.nn.Linear(xtr.shape[1], n_cls).to(xtr.device)
  opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
  for _ in range(steps):
    opt.zero_grad()
    F.cross_entropy(lin(xtr), ytr).backward()
    opt.step()
  with torch.no_grad():
    return (lin(xte).argmax(-1) == yte).float().mean().item()


def probe_answer(model, group: Group, k: int, n_train: int, n_test: int, rng, device) -> dict:
  vocab = Vocab(group.order)
  words = rng.integers(0, group.order, size=(n_train + n_test, k))
  states = np.stack([group.prefix_products(w) for w in words])
  prompt = np.concatenate(
    [np.full((len(words), 1), vocab.special("BOS")), words, np.full((len(words), 1), vocab.special("SEP"))], axis=1
  )
  feats = None
  for i in range(0, len(prompt), 512):
    hs = hidden_at_sep(model, torch.tensor(prompt[i : i + 512], device=device))
    feats = [h.cpu() for h in hs] if feats is None else [torch.cat([f, h.cpu()]) for f, h in zip(feats, hs)]
  out = {}
  for name, col in (("answer", k - 1), ("s1", 0)):
    y = torch.tensor(states[:, col])
    out[name] = [round(linear_probe(f[:n_train], y[:n_train], f[n_train:], y[n_train:], group.order), 4) for f in feats]
  return out


def direct_kstar(run: Path, fmt: str) -> int | None:
  """k* of the matching direct cell (same experiment, group, shape, pos, seed), if there is one."""
  name = run.name.replace(f"_{fmt}_", "_direct_", 1)
  f = run.parent / name / "final.json"
  return json.loads(f.read_text())["k_star"] if f.exists() else None


def run_dirs(roots: list[Path], allow_pretrained: bool) -> list[Path]:
  out = []
  for root in roots:
    for f in [root / "final.json"] if (root / "final.json").exists() else sorted(root.glob("*/final.json")):
      d = f.parent
      if not (d / "model.pt").exists():
        continue
      cfg = json.loads((d / "config.json").read_text())
      if cfg.get("fmt") in ("cot", "cot_echo") and (allow_pretrained or not cfg.get("pretrained")):
        out.append(d)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("roots", nargs="+", type=Path)
  ap.add_argument("--n", type=int, default=512)
  ap.add_argument("--k-max", type=int, default=256)
  ap.add_argument("--allow-pretrained", action="store_true")
  ap.add_argument("--probe-train", type=int, default=6144)
  ap.add_argument("--probe-test", type=int, default=2048)
  ap.add_argument("--out", type=Path, default=Path("runs/strand_b/bc5_interventions"))
  ap.add_argument("--seed", type=int, default=20261130)
  args = ap.parse_args()
  device = get_device()
  args.out.mkdir(parents=True, exist_ok=True)
  for run in run_dirs(args.roots, args.allow_pretrained):
    out_f = args.out / f"{run.parent.name}__{run.name}.json"
    if out_f.exists():
      continue
    cfg, final = json.loads((run / "config.json").read_text()), json.loads((run / "final.json").read_text())
    fmt, group = cfg["fmt"], get_group(cfg["group"])
    try:
      model = load_model(run / "model.pt", device)
    except (KeyError, RuntimeError, TypeError) as e:  # pre-format checkpoints (b1_pilot)
      print(f"{run} skipped: {type(e).__name__}", flush=True)
      continue
    model.eval()
    kd, kstar = direct_kstar(run, fmt), final["k_star"]
    K = int(final.get("k_cur_final") or cfg["k_train_max"])
    # where CoT works (k <= k*), plus the first grid k above k* if still within training lengths
    ks = [k for k in KS if k <= min(kstar, args.k_max)]
    ks += [k for k in KS if kstar < k <= min(K, args.k_max)][:1]
    chance = 1 / group.order
    per_step = 1 if fmt == "cot" else 2
    rows = []
    for k in ks:
      rng = np.random.default_rng([args.seed, k])  # paired across runs of a group
      words = rng.integers(0, group.order, size=(args.n, k))
      bs = kv_batch(256 if k <= 64 else 64, k + 2 + per_step * k, model)
      acc = accuracy_at_k(model, group, fmt, k, args.n, np.random.default_rng([args.seed, k, 1]), device, bs)
      p = cot_step_reliability(model, group, k, min(args.n, 256), np.random.default_rng([args.seed, k, 2]), device, fmt)
      row = {"k": k, "k_le_kstar_direct": None if kd is None else k <= kd, "acc": round(acc, 4), "p": round(p, 4)}
      row["p_pow_k"] = round(p**k, 4)
      for j in sorted({max(1, k // 4), max(1, k // 2), max(1, 3 * k // 4)}):
        for kind in INTERVENTIONS:
          if kind == "shuffle" and j < 2:
            continue
          prompt, ans, follow = intervene(group, fmt, words, j, kind, rng)
          pred = continue_greedy(model, prompt, per_step * (k - j), group.order, device, bs)
          r = {"acc": round(float((pred == ans).mean()), 4), "follow": round(float((pred == follow).mean()), 4)}
          row[f"{kind}_j{j}"] = r
        clean = row[f"clean_j{j}"]["acc"]
        if clean - chance > 0.05:
          row[f"foreign_retention_j{j}"] = round((row[f"foreign_j{j}"]["acc"] - chance) / (clean - chance), 4)
      rows.append(row)
      print(
        f"{run.parent.name}/{run.name} k={k} acc={acc:.3f} p^k={p**k:.3f} "
        f"corrupt_follow(j=k/2)={row[f'corrupt_j{max(1, k // 2)}']['follow']}",
        flush=True,
      )
    k_probe = min(16, kstar) if kstar else 4
    probe = probe_answer(
      model, group, k_probe, args.probe_train, args.probe_test, np.random.default_rng(args.seed), device
    )
    result = {
      "run": str(run),
      "group": cfg["group"],
      "fmt": fmt,
      "pos": cfg.get("pos"),
      "n_layers": cfg.get("n_layers"),
      "k_star": kstar,
      "k_star_direct": kd,
      "chance": round(chance, 4),
      "rows": rows,
      "probe": {"k": k_probe, "chance": round(chance, 4), **probe},
    }
    out_f.write_text(json.dumps(result, indent=1))
    del model
    if device.type == "mps":
      torch.mps.empty_cache()


if __name__ == "__main__":
  main()
