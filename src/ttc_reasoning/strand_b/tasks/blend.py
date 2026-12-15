"""Blended multi-group word problems: one shared 192-token vocabulary, per-row groups.

The existing `word_problem.Vocab` allocates `order + 5` ids and therefore cannot
represent four groups in one batch (24/60/60/168).  This module is the blend
workstream's own task layer:

    elements      0 .. 167   (the same id space for every group; token i is
                              element i of the active group's table)
    BOS 168 SEP 169 EOS 170 EQ 171 DEMO_SEP 172 THINK 173 NO_THINK 174 PAD 175
    tags          176 .. 182  (<Z60> <S4> <A5> <PSL27> <S5> <Z30> <D30>)
    vocab         192

A token id means an element of the *active* group; token 47 in Z60 and token 47
in A5 are unrelated.  That is the point: the model must use the tag, the demos,
or the algebra.  Element ids stay within `group.order`, and the running state
starts at `group.identity` (76 for PSL(2,7), not 0), so the legacy PSL27
labelling is preserved rather than silently permuted.

Formats
-------
    direct      BOS [tag] [demos] x1..xk SEP | y EOS
    cot         BOS [tag] [demos] x1..xk SEP | THINK s1..sk EOS
    cot_echo    BOS [tag] [demos] x1..xk SEP | THINK x1 s1 .. xk sk EOS
    routed      ... SEP | NO_THINK y EOS                  (Z60, oracle)
                         | THINK x1 s1 .. xk sk EOS        (S4, A5, PSL27)
    icl demos   a b = c ;   (5 tokens each)

`answer_pos[i]` is the logits position whose argmax predicts the final product;
`route_pos[i]` predicts NO_THINK/THINK.  Both are evaluated from one forward.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import torch

from ttc_reasoning.strand_b.tasks.groups import get_group

MAX_ORDER = 168
BOS, SEP, EOS, EQ, DEMO_SEP, THINK, NO_THINK, PAD = range(168, 176)
TAGS = {
  "Z60": 176, "S4": 177, "A5": 178, "PSL27": 179, "S5": 180, "Z30": 181, "D30": 182,
  "A5P0": 183, "A5P30": 184, "A5P60": 185, "Z60P0": 186, "Z60P60": 187,
}
# Relabelled copies of a group (Proposal 4 / 5 overlap pilot): name -> (base group, token offset). Element g of the
# base group is written as token offset + PI[g], with PI a fixed random permutation of the 60 ids that is not an
# automorphism of A5, so the copy has a different multiplication table on its tokens. With A5 on tokens 0..59:
# A5P60 shares no token with A5, A5P30 shares tokens 30..59, A5P0 shares all 60.
# Z60P0 / Z60P60: the same relabelling applied to Z60, a non-isomorphic partner of the same order (no relabelling of
# inputs and outputs turns it into A5, so a shared-core solution is ruled out by construction).
RELABEL = {"A5P0": ("A5", 0), "A5P30": ("A5", 30), "A5P60": ("A5", 60), "Z60P0": ("Z60", 0), "Z60P60": ("Z60", 60)}
PI_SEED = 20261214


def base_group(name: str) -> str:
  return RELABEL[name][0] if name in RELABEL else name


def relabel_perm(order: int = 60) -> torch.Tensor:
  return torch.randperm(order, generator=torch.Generator().manual_seed(PI_SEED))


def token_map(name: str) -> torch.Tensor:
  """(MAX_ORDER,) element id -> token id for the group `name` (identity for ordinary groups)."""
  tm = torch.arange(MAX_ORDER)
  if name in RELABEL:
    order = get_group(base_group(name)).order
    tm[:order] = RELABEL[name][1] + relabel_perm(order)
  return tm
VOCAB = 192
GROUPS4 = ["Z60", "S4", "A5", "PSL27"]
ALL_GROUPS = GROUPS4 + ["S5", "Z30", "D30"] + list(RELABEL)
BLEND_W = {"Z60": 0.20, "S4": 0.20, "A5": 0.25, "PSL27": 0.35}
BLEND_W_EQ = {g: 0.25 for g in GROUPS4}
EVAL_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384)
FORMATS = ("direct", "cot", "cot_echo", "routed")
ROUTE_TOKEN = {"think": THINK, "no_think": NO_THINK}


@dataclass(frozen=True)
class BlendTask:
  groups: list[str] = field(default_factory=lambda: list(GROUPS4))
  fmt: str = "direct"
  tagged: bool = True
  demos: int = 0
  route: dict = field(default_factory=dict)
  k_cap: int = 192
  group_weights: dict = field(default_factory=dict)
  k_min: int = 1

  def weights(self) -> dict[str, float]:
    if not self.group_weights:
      return {g: 1.0 / len(self.groups) for g in self.groups}
    w = {g: float(self.group_weights.get(g, 1.0 / len(self.groups))) for g in self.groups}
    s = sum(w.values())
    return {g: v / s for g, v in w.items()}

  def route_for(self, group: str) -> str:
    return self.route.get(group, self.route.get("default", "think"))

  def validate(self) -> None:
    assert self.fmt in FORMATS, self.fmt
    assert self.demos in (0, 1, 2, 4), self.demos
    assert 1 <= self.k_cap <= 256, self.k_cap
    for g in self.groups:
      get_group(base_group(g))


@dataclass
class Batch:
  ids: torch.Tensor
  labels: torch.Tensor
  answer_pos: torch.Tensor
  answer_token: torch.Tensor
  route_pos: torch.Tensor
  route_token: torch.Tensor
  groups: list[str]
  k: torch.Tensor
  fmt: str
  lengths: torch.Tensor
  pre: torch.Tensor
  x: torch.Tensor

  def to(self, device: torch.device) -> "Batch":
    return Batch(
      ids=self.ids.to(device), labels=self.labels.to(device),
      answer_pos=self.answer_pos.to(device), answer_token=self.answer_token.to(device),
      route_pos=self.route_pos.to(device), route_token=self.route_token.to(device),
      groups=self.groups, k=self.k.to(device), fmt=self.fmt, lengths=self.lengths.to(device),
      pre=self.pre.to(device), x=self.x.to(device),
    )


_TABLES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def tables(groups: Sequence[str], device=None) -> tuple[torch.Tensor, torch.Tensor]:
  """(n_groups, 168, 168) table and (n_groups,) identity, padded with zeros."""
  key = (tuple(groups), str(device))
  if key not in _TABLES:
    mul = torch.zeros((len(groups), MAX_ORDER, MAX_ORDER), dtype=torch.long)
    ident = torch.zeros((len(groups),), dtype=torch.long)
    for i, name in enumerate(groups):
      g = get_group(base_group(name))
      mul[i, : g.order, : g.order] = torch.from_numpy(g.table).long()
      ident[i] = g.identity
    if device is not None:
      mul, ident = mul.to(device), ident.to(device)
    _TABLES[key] = (mul, ident)
  return _TABLES[key]


def _gen(device: torch.device, seed: int) -> torch.Generator:
  return torch.Generator(device=device).manual_seed(seed)


def _draw_elements(rng, gi: torch.Tensor, orders: torch.Tensor, shape) -> torch.Tensor:
  u = torch.rand(shape, generator=rng, device=gi.device)
  scale = orders.to(u.dtype).reshape(-1, *([1] * (len(shape) - 1)))
  return torch.floor(u * scale).long()


def prefix_states(mul: torch.Tensor, gi: torch.Tensor, x: torch.Tensor, ident: torch.Tensor) -> torch.Tensor:
  n, k = x.shape
  s = torch.zeros((n, k), dtype=torch.long, device=x.device)
  prev = ident[gi].clone()
  for t in range(k):
    prev = mul[gi, prev, x[:, t]]
    s[:, t] = prev
  return s


def build_batch(task: BlendTask, k: torch.Tensor, groups: Sequence[str], *, device, rng,
                route_tokens: torch.Tensor | None = None) -> Batch:
  task.validate()
  dev = torch.device(device)
  n = len(groups)
  gi = torch.tensor([ALL_GROUPS.index(g) for g in groups], dtype=torch.long, device=dev)
  orders = torch.tensor([get_group(base_group(g)).order for g in groups], dtype=torch.long, device=dev)
  mul, ident = tables(ALL_GROUPS, dev)
  k = k.to(dev)
  K = int(k.max().item())
  x = _draw_elements(rng, gi, orders, (n, K))
  s = prefix_states(mul, gi, x, ident)

  m = task.demos
  if m:
    a = _draw_elements(rng, gi, orders, (n, m))
    b = _draw_elements(rng, gi, orders, (n, m))
    c = mul[gi[:, None], a, b]
  else:
    a = b = c = torch.zeros((n, 0), dtype=torch.long, device=dev)

  routed = task.fmt == "routed"
  tag_ids = torch.tensor([TAGS[g] for g in groups], dtype=torch.long, device=dev)
  pre = 1 + int(task.tagged) + 5 * m + k + 1
  want = torch.zeros((n,), dtype=torch.long, device=dev)
  if routed:
    want = (route_tokens.to(dev).long() if route_tokens is not None else
            torch.tensor([ROUTE_TOKEN[task.route_for(g)] for g in groups], dtype=torch.long, device=dev))
  body = {"direct": torch.full_like(k, 2), "cot": k + 2, "cot_echo": 2 * k + 2,
          "routed": torch.where(want == NO_THINK, torch.full_like(k, 3), 2 * k + 3)}[task.fmt]
  body_max = int(body.max())
  T = int((pre + body).max().item())
  ids = torch.full((n, T), PAD, dtype=torch.long, device=dev)
  labels = torch.full((n, T), -100, dtype=torch.long, device=dev)
  rows = torch.arange(n, device=dev)
  kmask = torch.arange(K, device=dev)[None, :] < k[:, None]

  ids[:, 0] = BOS
  col = 1
  if task.tagged:
    ids[:, col] = tag_ids
    col += 1
  for d in range(m):
    ids[:, col + 0] = a[:, d]
    ids[:, col + 1] = b[:, d]
    ids[:, col + 2] = EQ
    ids[:, col + 3] = c[:, d]
    ids[:, col + 4] = DEMO_SEP
    col += 5
  xcols = col + torch.arange(K, device=dev)[None, :]
  ids[rows[:, None].expand(n, K)[kmask], xcols.expand(n, K)[kmask]] = x[kmask]
  ids[rows, pre - 1] = SEP

  route_pos = torch.full((n,), -1, dtype=torch.long, device=dev)
  route_token = torch.zeros((n,), dtype=torch.long, device=dev)
  ans_pos = (pre - 1).clone()
  b = 0

  def write(mask: torch.Tensor, j: int, values: torch.Tensor) -> None:
    if j < body_max:
      ids[mask, pre[mask] + j] = values

  if routed:
    ids[rows, pre] = want
    labels[rows, pre - 1] = want
    route_pos[:] = pre - 1
    route_token[:] = want
    b = 1
    is_nt, is_th = want == NO_THINK, want != NO_THINK
    if bool(is_nt.any()):
      write(is_nt, b, s[is_nt, k[is_nt] - 1])
      write(is_nt, b + 1, torch.full_like(want[is_nt], EOS))
      labels[is_nt, pre[is_nt] + b - 1] = s[is_nt, k[is_nt] - 1]
      labels[is_nt, pre[is_nt] + b] = EOS
      ans_pos[is_nt] = pre[is_nt] + b - 1
    if bool(is_th.any()):
      write(is_th, b, torch.full_like(want[is_th], THINK))
      labels[is_th, pre[is_th] + b - 1] = THINK
      for t in range(K):
        mm = is_th & kmask[:, t]
        if not bool(mm.any()):
          continue
        write(mm, b + 1 + 2 * t, x[mm, t])
        write(mm, b + 2 + 2 * t, s[mm, t])
        labels[mm, pre[mm] + b + 2 * t] = x[mm, t]
        labels[mm, pre[mm] + b + 1 + 2 * t] = s[mm, t]
      end = pre + b + 1 + 2 * k
      ids[is_th, end[is_th]] = EOS
      labels[is_th, end[is_th] - 1] = EOS
      ans_pos[is_th] = pre[is_th] + b + 2 * k[is_th] - 1
  elif task.fmt == "direct":
    ids[rows, pre] = s[rows, k - 1]
    ids[rows, pre + 1] = EOS
    labels[rows, pre - 1] = s[rows, k - 1]
    labels[rows, pre] = EOS
    ans_pos[:] = pre - 1
  elif task.fmt == "cot":
    ids[rows, pre] = THINK
    labels[rows, pre - 1] = THINK
    for t in range(K):
      mm = kmask[:, t]
      ids[mm, pre[mm] + 1 + t] = s[mm, t]
      labels[mm, pre[mm] + t] = s[mm, t]
    end = pre + 1 + k
    ids[rows, end] = EOS
    labels[rows, end - 1] = EOS
    ans_pos[:] = pre + k - 1
  elif task.fmt == "cot_echo":
    ids[rows, pre] = THINK
    labels[rows, pre - 1] = THINK
    for t in range(K):
      mm = kmask[:, t]
      ids[mm, pre[mm] + 1 + 2 * t] = x[mm, t]
      ids[mm, pre[mm] + 2 + 2 * t] = s[mm, t]
      labels[mm, pre[mm] + 2 * t] = x[mm, t]
      labels[mm, pre[mm] + 1 + 2 * t] = s[mm, t]
    end = pre + 1 + 2 * k
    ids[rows, end] = EOS
    labels[rows, end - 1] = EOS
    ans_pos[:] = pre + 2 * k - 1
  else:
    raise ValueError(task.fmt)

  lens = (ids != PAD).sum(1)
  assert bool(((ids == PAD) == (torch.arange(T, device=dev)[None, :] >= lens[:, None])).all()), "internal padding"
  assert bool((ans_pos >= 0).all() and (ans_pos + 1 < T).all())
  answer = s[rows, k - 1]
  if any(g in RELABEL for g in groups):  # write elements as the relabelled groups' tokens
    tm = _token_maps(dev)[gi]  # (n, MAX_ORDER)
    el = ids < MAX_ORDER
    ids = torch.where(el, tm.gather(1, ids.clamp_max(MAX_ORDER - 1)), ids)
    el = (labels >= 0) & (labels < MAX_ORDER)
    labels = torch.where(el, tm.gather(1, labels.clamp(0, MAX_ORDER - 1)), labels)
    answer = tm[rows, answer]
  return Batch(ids, labels, ans_pos, answer, route_pos, route_token, list(groups), k, task.fmt, lens, pre, x)


_TM: dict[str, torch.Tensor] = {}


def _token_maps(device) -> torch.Tensor:
  key = str(device)
  if key not in _TM:
    _TM[key] = torch.stack([token_map(g) for g in ALL_GROUPS]).to(device)
  return _TM[key]


def _row_length(task: BlendTask, group: str, k: int) -> int:
  routed = 3 if task.route_for(group) == "no_think" else 2 * k + 3
  return (1 + int(task.tagged) + 5 * task.demos + k + 1) + {
    "direct": 2, "cot": k + 2, "cot_echo": 2 * k + 2, "routed": routed,
  }[task.fmt]


def sample_train_batches(task: BlendTask, k_cur: dict[str, int], *, rng, token_budget: int = 16384) -> list[tuple[str, float, Batch]]:
  """One (group, weight, sub-batch) per group, built on the CPU.

  Each group gets `weight * token_budget` positions at its own curriculum length, so group weights are shares of
  tokens (not rows), short-k groups are not padded to the longest group's length, and a single-group task
  reproduces the Strand B batch (token_budget // row length rows, k uniform on [1, k_cur]).  The trainer sums
  weight * (mean loss of the sub-batch).
  """
  out = []
  for g, w in task.weights().items():
    hi = max(1, k_cur[g])
    n = max(8, int(w * token_budget) // _row_length(task, g, hi))
    k = torch.randint(min(task.k_min, hi), hi + 1, (n,), generator=rng)
    out.append((g, w, build_batch(task, k, [g] * n, device="cpu", rng=rng)))
  return out


def sample_eval_batch(task: BlendTask, group: str, k: int, n: int, *, device, seed: int,
                      route: str | None = None, route_tokens: torch.Tensor | None = None) -> Batch:
  dev = torch.device(device)
  sub = BlendTask(groups=[group], fmt=task.fmt, tagged=task.tagged, demos=task.demos,
                  k_cap=task.k_cap, route=task.route, group_weights={group: 1.0})
  if route_tokens is not None:
    route_tokens = route_tokens.to(dev).long()
  elif task.fmt == "routed" and route is not None:
    route_tokens = torch.full((n,), ROUTE_TOKEN[route], dtype=torch.long, device=dev)
  # drawn on the CPU: the same seed scores the same words on every machine
  rng = _gen(torch.device("cpu"), seed + 17)
  kk = torch.full((n,), k, dtype=torch.long)
  return build_batch(sub, kk, [group] * n, device="cpu", rng=rng, route_tokens=route_tokens).to(dev)


def eval_grid(k_cap: int) -> list[int]:
  grid = [k for k in EVAL_GRID if k <= k_cap]
  if not grid or grid[-1] != k_cap:
    grid.append(k_cap)
  return sorted(set(grid))


def bayes_word_acc(x: torch.Tensor, group: str, groups: Sequence[str], priors: dict | None = None) -> torch.Tensor:
  """Per word: the probability that the Bayes-optimal (argmax) answer is right when the group is not shown.

  x is (n, k), drawn uniformly from `group`.  P(g | x) is proportional to prior(g) * |g|^-k if every x_t < |g|, else 0.
  Groups that give the same product pool their mass; ties between answers are split evenly.
  """
  x = x.cpu()
  n, k = x.shape
  mul, ident = tables(ALL_GROUPS)
  logp, ans = [], []
  for g in groups:
    order = get_group(base_group(g)).order
    gi = torch.full((n,), ALL_GROUPS.index(g), dtype=torch.long)
    ans.append(prefix_states(mul, gi, x, ident)[:, -1])
    prior = 1.0 if priors is None else priors.get(g, 0.0)
    lp = math.log(prior) - k * math.log(order) if prior > 0 else -math.inf
    logp.append(torch.where(x.max(1).values < order, torch.tensor(lp, dtype=torch.float64), -math.inf))
  post = torch.softmax(torch.stack(logp, 1), dim=1)  # (n, G)
  ans = torch.stack(ans, 1)
  same = ans[:, :, None] == ans[:, None, :]
  mass = (same * post[:, None, :]).sum(2)  # posterior mass of each group's answer
  best = mass >= mass.max(1, keepdim=True).values * (1 - 1e-9)
  n_tied = (best / same.sum(2)).sum(1)  # distinct answers tied for the maximum
  return best[:, list(groups).index(group)] / n_tied


def bayes_ceiling(group: str, groups: Sequence[str], k: int, n: int, seed: int, priors: dict | None = None) -> float:
  """Monte Carlo mean of `bayes_word_acc` over n random words of `group`.

  Only the prior-weighted average over groups bounds a model; a single group's value can be beaten by a model that
  trades the other groups away.
  """
  x = torch.randint(0, get_group(base_group(group)).order, (n, k), generator=_gen(torch.device("cpu"), seed))
  return float(bayes_word_acc(x, group, groups, priors).mean())
