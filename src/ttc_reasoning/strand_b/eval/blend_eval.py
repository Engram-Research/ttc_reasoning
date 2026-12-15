"""Evaluation for blend cells: greedy horizons, routing, and teacher-forced diagnostics.

Primary horizon (matches the rest of Strand B): **greedy end-to-end**.  For
direct one token is generated; for cot k states, for cot_echo 2k (x,s) pairs;
for routed the route token is read at SEP, then the chosen branch is generated
(NO_THINK -> answer, THINK -> THINK + 2k echo tokens).  No oracle state is fed
back.  `acc_tf` and `step_p` are diagnostics only: teacher forcing is useful
for locating a broken step, not for claiming a horizon.

`k_star` is `eval/kstar.k_star` (integer contiguous envelope).  `k90` is the
log2-interpolated crossing from `results_table.k90`, stored separately, so the
names keep the meanings they have in `runs_master.md`.
"""
from __future__ import annotations

from typing import Sequence

import torch

from ttc_reasoning.strand_b.eval.kstar import k_star
from ttc_reasoning.strand_b.eval.results_table import k90 as k90_float
from ttc_reasoning.strand_b.eval.results_table import wilson
from ttc_reasoning.strand_b.tasks.blend import (
  NO_THINK, THINK, Batch, BlendTask, ROUTE_TOKEN, bayes_word_acc, sample_eval_batch,
)
from ttc_reasoning.strand_b.train import runtime


def _chunks(n: int, size: int):
  for s in range(0, n, size):
    yield s, min(n, s + size)


def _greedy_once(model, ids: torch.Tensor, n_new: int, *, amp) -> torch.Tensor:
  """Prompt -> n_new greedy element tokens (special/control tokens are in the prompt)."""
  with runtime.amp_ctx(ids.device, amp):
    return model.greedy_extend(ids, n_new, 168)


@torch.no_grad()
def accuracy_greedy(model, task: BlendTask, group: str, k: int, *, n: int = 512, device,
                    seed: int, route: str = "auto", amp=None, batch: int = 128) -> dict:
  """Greedy answer accuracy.  `route='auto'` uses the model's SEP readout for routed tasks."""
  model.eval()
  oracle = task.route_for(group) if task.fmt == "routed" else None
  hits, route_hits, valid_hits, ceiling = [], [], [], []
  ambiguous = not task.tagged and task.demos == 0 and group in task.groups
  for ci, (start, m) in enumerate(_chunks(n, batch)):
    b = sample_eval_batch(task, group, k, m, device=device, seed=seed + 100003 * ci + 7919 * k,
                          route=oracle)
    if ambiguous:
      ceiling.append(bayes_word_acc(b.x, group, task.groups))
    pre = int(b.pre[0])
    rows = torch.arange(m, device=device)
    if task.fmt == "routed":
      with runtime.amp_ctx(device, amp):
        logits = model(b.ids)
      r = logits[rows, b.route_pos].argmax(-1)
      chosen = r if route == "auto" else torch.full_like(r, ROUTE_TOKEN[oracle])
      valid = (chosen == THINK) | (chosen == NO_THINK)
      chosen = torch.where(valid, chosen, torch.full_like(chosen, THINK))
      prompt = torch.cat([b.ids[:, :pre], chosen[:, None]], dim=1)
      is_th = chosen == THINK
      pred = torch.empty(m, dtype=torch.long, device=device)
      if bool(is_th.any()):
        idx = is_th.nonzero(as_tuple=False).squeeze(1)
        p = torch.cat([prompt[idx], torch.full((idx.numel(), 1), THINK, dtype=torch.long, device=device)], dim=1)
        pred[idx] = _greedy_once(model, p, 2 * k, amp=amp)[:, -1]
      if bool((~is_th).any()):
        idx = (~is_th).nonzero(as_tuple=False).squeeze(1)
        pred[idx] = _greedy_once(model, prompt[idx], 1, amp=amp)[:, -1]
      hit = (pred == b.answer_token) & valid
      hits.append(hit.cpu().float())
      route_hits.append((chosen == b.route_token).cpu().float())
      valid_hits.append(valid.cpu().float())
    elif task.fmt == "direct":
      p = b.ids[:, :pre]
      pred = _greedy_once(model, p, 1, amp=amp)[:, -1]
      hits.append((pred == b.answer_token).cpu().float())
    else:
      p = torch.cat([b.ids[:, :pre], torch.full((m, 1), THINK, dtype=torch.long, device=device)], dim=1)
      new = k if task.fmt == "cot" else 2 * k
      pred = _greedy_once(model, p, new, amp=amp)[:, -1]
      hits.append((pred == b.answer_token).cpu().float())
  out = {"acc": float(torch.cat(hits).mean()) if hits else 0.0}
  if ceiling:
    out["bayes_ceiling"] = float(torch.cat(ceiling).mean())  # equal priors, on the same words as `acc`
  if route_hits:
    out["route_acc"] = float(torch.cat(route_hits).mean())
    out["valid_route_frac"] = float(torch.cat(valid_hits).mean())
  return out


@torch.no_grad()
def accuracy_tf(model, task: BlendTask, group: str, k: int, *, n: int = 512, device,
                seed: int, amp=None, chunk: int = 128, trace: bool = False) -> dict:
  """Teacher-forced final-state accuracy, route readout and per-step reliability (diagnostics)."""
  model.eval()
  oracle = task.route_for(group) if task.fmt == "routed" else None
  hits, routes, choices, costs, trace_hits, trace_n = [], [], [], [], 0.0, 0
  for ci, (start, m) in enumerate(_chunks(n, chunk)):
    b = sample_eval_batch(task, group, k, m, device=device, seed=seed + 100003 * ci + 7919 * k,
                          route=oracle)
    with runtime.amp_ctx(device, amp):
      logits = model(b.ids)
    logits = logits.float()
    rows = torch.arange(m, device=device)
    hits.append((logits[rows, b.answer_pos].argmax(-1).cpu() == b.answer_token.cpu()).float())
    costs.append(b.lengths.float().cpu())
    if oracle is not None:
      r = logits[rows, b.route_pos].argmax(-1)
      routes.append((r.cpu() == b.route_token.cpu()).float())
      choices.append(r.cpu())
    if trace and k <= 64 and oracle != "no_think" and task.fmt in ("cot", "cot_echo", "routed"):
      pos = _trace_positions(b, device)
      kmask = torch.arange(pos.shape[1], device=device)[None, :] < b.k.to(device)[:, None]
      for t in range(pos.shape[1]):
        mm = kmask[:, t]
        if not bool(mm.any()):
          continue
        p = pos[mm, t]
        rr = torch.arange(p.shape[0], device=device)
        hit = logits[rr, p].argmax(-1) == b.ids[mm, p + 1]
        trace_hits += float(hit.float().sum())
        trace_n += int(mm.sum())
  acc = float(torch.cat(hits).float().mean()) if hits else 0.0
  out = {"acc": acc, "n": n, "ci": wilson(acc, n)}
  if routes:
    out["route_acc"] = float(torch.cat(routes).float().mean())
    out["choose_think"] = float((torch.cat(choices) == THINK).float().mean())
    out["seq_tokens"] = float(torch.cat(costs).mean())
  if trace_n:
    out["trace_acc"] = trace_hits / trace_n
  return out


def _trace_positions(b: Batch, device) -> torch.Tensor:
  k = b.k.to(device)
  K = int(k.max().item())
  pre = b.pre.to(device)
  t = torch.arange(K, device=device)[None, :]
  if b.fmt == "cot":
    return pre[:, None] + t
  if b.fmt == "cot_echo":
    return pre[:, None] + 1 + 2 * t
  if b.fmt == "routed":
    return pre[:, None] + 2 + 2 * t
  return torch.zeros((b.ids.shape[0], 1), dtype=torch.long, device=device)


def evaluate(model, task: BlendTask, groups: Sequence[str], ks: Sequence[int], *, n: int = 512,
             device, seed: int = 999_999, amp=None) -> dict:
  out = {"groups": {}, "grid": list(ks), "n_per_length": n, "seed": seed}
  for gi, g in enumerate(groups):
    curve = []
    for k in ks:
      gr = accuracy_greedy(model, task, g, int(k), n=n, device=device, seed=seed + gi * 10_007,
                           route="auto" if task.fmt == "routed" else "oracle", amp=amp)
      tf = accuracy_tf(model, task, g, int(k), n=n, device=device, seed=seed + gi * 10_007,
                       amp=amp, trace=int(k) <= 64)
      row = {"k": int(k), "acc": gr["acc"], "acc_tf": tf["acc"],
             "step_p": tf.get("trace_acc"), "seq_tokens": tf.get("seq_tokens")}
      if "bayes_ceiling" in gr:
        row["bayes_ceiling"] = gr["bayes_ceiling"]
      if task.fmt == "routed":
        # greedy under the oracle route, for the routing-vs-trace decomposition
        oracle = accuracy_greedy(model, task, g, int(k), n=n, device=device,
                                 seed=seed + gi * 10_007, route="oracle", amp=amp)
        row.update({"route_acc": gr.get("route_acc"), "valid_route_frac": gr.get("valid_route_frac"),
                    "acc_oracle_route": oracle["acc"]})
      curve.append(row)
    acc = {r["k"]: r["acc"] for r in curve}
    acc_tf = {r["k"]: r["acc_tf"] for r in curve}
    entry = {
      "group": g,
      "curve": curve,
      "k_star": k_star(acc),
      "k_star_tf": k_star(acc_tf),
      "k90": k90_float(acc),
      "k_first_fail": next((r["k"] for r in curve if r["acc"] < 0.9), curve[-1]["k"]),
      "censored": curve[-1]["acc"] >= 0.9,
      "threshold": 0.9,
    }
    out["groups"][g] = entry
  if not task.tagged and task.demos == 0 and set(task.groups) <= set(groups):
    # the equal-weight mean over the candidate groups is what no model can beat (up to sampling error)
    rows = {g: {r["k"]: r for r in out["groups"][g]["curve"]} for g in task.groups}
    out["ambiguous"] = [{"k": int(k), **{f"{m}_mean": sum(rows[g][int(k)][m] for g in task.groups) / len(task.groups)
                                         for m in ("acc", "bayes_ceiling")}} for k in ks]
  return out
