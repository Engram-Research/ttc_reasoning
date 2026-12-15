"""Accuracy-vs-k evaluation and k* for the word-problem tasks.

The answer must come from the model's own outputs:
  direct, dense: one forward pass, read the logit at SEP.
  filler: the FILL positions are fixed inputs, so one forward pass over the full sequence is honest;
          read the logit at the last FILL position.
  fill_states: as filler; s_k is read at the (k-1)-th FILL (the position where cot predicts it).
  copy, think_echo: greedy generation, as cot (k + 1 and 2k tokens; the FILL tag of think_echo is given).
  cot, cot_echo: greedy generation of all k (or 2k) post-SEP tokens, then compare the last one.
          Teacher forcing would leak the states, so it is only used for per-step reliability,
          never for accuracy.
"""

import numpy as np
import torch

from ttc_reasoning.strand_b.tasks.groups import Group
from ttc_reasoning.strand_b.tasks.word_problem import Format, Vocab, encode


def _words(group: Group, k: int, n: int, rng: np.random.Generator) -> np.ndarray:
  return rng.integers(0, group.order, size=(n, k))


def kv_batch(cap: int, seq: int, model, budget: float = 4e8) -> int:
  """Batch size for generation: at most `cap`, with batch x seq x depth x d_model <= budget (the KV cache,
  ~3 GB in fp32 at the default budget). Words are drawn row by row from one stream, so the batch size does not
  change which words are scored. Models without a Tier X config (Tier P) keep `cap`."""
  cfg = getattr(model, "cfg", None)
  depth, d = getattr(model, "depth", None), getattr(cfg, "d_model", None)
  if not depth or not d:
    return cap
  return max(8, min(cap, int(budget // (seq * depth * d))))


@torch.no_grad()
def accuracy_at_k(
  model, group: Group, fmt: Format, k: int, n: int, rng: np.random.Generator, device, batch_size: int = 256
) -> float:
  model.eval()
  vocab = Vocab(group.order)
  correct = 0
  for start in range(0, n, batch_size):
    words = _words(group, k, min(batch_size, n - start), rng)
    answers = torch.tensor(np.array([group.prefix_products(w)[-1] for w in words]), device=device)
    if fmt in ("direct", "filler", "dense", "fill_states"):
      seqs = [encode(w, group, fmt, vocab)[0] for w in words]
      ids = torch.tensor(seqs, device=device)  # equal length within a fixed k
      # the answer token sits at -2; it is predicted from position -3 (fill_states: the last FILL sits at -2)
      pred = model(ids[:, :-2])[:, -1, : group.order].argmax(-1)
    else:
      prompt = [encode(w, group, "direct", vocab)[0][: k + 2] for w in words]  # BOS x_1..x_k SEP
      if fmt == "think_echo":
        prompt = [[*p, vocab.special("FILL")] for p in prompt]
      ids = torch.tensor(prompt, device=device)
      n_new = {"cot": k, "copy": k + 1}.get(fmt, 2 * k)
      if hasattr(model, "greedy_extend"):  # Tier P: KV-cached generation
        ids = model.greedy_extend(ids, n_new, group.order)
      else:
        for _ in range(n_new):
          nxt = model(ids)[:, -1, : group.order].argmax(-1, keepdim=True)
          ids = torch.cat([ids, nxt], dim=1)
      pred = ids[:, -1]
    correct += (pred == answers).sum().item()
  model.train()
  return correct / n


@torch.no_grad()
def cot_step_reliability(
  model, group: Group, k: int, n: int, rng: np.random.Generator, device, fmt: Format = "cot"
) -> float:
  """Per-step accuracy p of CoT state tokens under teacher forcing (single-step premise check)."""
  model.eval()
  vocab = Vocab(group.order)
  words = _words(group, k, n, rng)
  # state token positions: cot k+2..2k+1; cot_echo k+3, k+5, .., 3k+1
  pos = torch.arange(k + 2, 2 * k + 2) if fmt == "cot" else torch.arange(k + 3, 3 * k + 2, 2)
  pos = pos.to(device)
  hits = 0.0
  bs = max(1, 2**18 // (3 * k + 3))  # chunked so long k (up to 2048) fits in memory
  for i in range(0, n, bs):
    ids = torch.tensor([encode(w, group, fmt, vocab)[0] for w in words[i : i + bs]], device=device)
    pred = model(ids[:, :-1])[:, :, : group.order].argmax(-1)  # pred[:, j] predicts ids[:, j + 1]
    hits += (pred[:, pos - 1] == ids[:, pos]).float().sum().item()
  model.train()
  return hits / (n * k)


def k_star(curve: dict[int, float], threshold: float = 0.9) -> int:
  """Largest k such that accuracy >= threshold at every evaluated k' <= k (0 if none)."""
  best = 0
  for k in sorted(curve):
    if curve[k] < threshold:
      break
    best = k
  return best
