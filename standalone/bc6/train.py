"""B-C6 a and c (strand B, B5 extrapolation), standalone: one file, no package install.

T3  k-hop composition over facts learned from separate fact documents
T4  counterfactual state machine, rules in context
T6  permutation transfer: train on solvable subgroups of S7 (Z12, S4, AGL(1,7)), test on A5 and PSL(2,7)

Novelty splits: n1 (new instance), n3 (held-out adjacent pairs), n4 (backward queries, never in training),
A5/PSL27 (T6 complexity class, N4c); N2 = every split also scored at 1.5x and 2x the longest trained length.
Copied from the ttc_reasoning repo (models/transformer.py, tasks/extrap.py, train/extrap_trainer.py,
train/runtime.py), so results match the repo's `trainer: extrap` cells (fp32; no torch.compile off CUDA).

  python train.py --grid pilot              # optional 6-cell learnability check (seed 0, RoPE, 20k steps)
  python train.py --grid bc6c               # T6, 21 cells
  python train.py --grid bc6a               # T3 + T4, 42 cells
  python train.py --task T6 --fmt cot_echo --n-layers 8 --steps 2000   # one cell, any ExtrapConfig field

Cells are skipped once runs/<grid>/<cell>/final.json exists, an interrupted cell resumes from its checkpoint
(every 15 min), and several processes can run the same grid (each cell is claimed with a .lock file).
"""

import argparse
import contextlib
import itertools
import json
import math
import os
import random
import socket
import time
import traceback
from dataclasses import asdict, dataclass, field
from functools import cached_property
from itertools import permutations
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------------------------------------
# Device and schedule helpers


def get_device(prefer: str | None = None) -> torch.device:
  """Return the requested device, else CUDA, else MPS, else CPU."""
  if prefer is not None:
    return torch.device(prefer)
  if torch.cuda.is_available():
    return torch.device("cuda")
  if torch.backends.mps.is_available():
    return torch.device("mps")
  return torch.device("cpu")


def seed_everything(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  os.environ["PYTHONHASHSEED"] = str(seed)


def lr_at(step: int, cfg: "ExtrapConfig") -> float:
  if step < cfg.warmup:
    return cfg.lr * (step + 1) / cfg.warmup
  if cfg.lr_schedule == "constant":
    return cfg.lr
  progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
  return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


def k_star(curve: dict[int, float], threshold: float = 0.9) -> int:
  """Largest k such that accuracy >= threshold at every evaluated k' <= k (0 if none)."""
  best = 0
  for k in sorted(curve):
    if curve[k] < threshold:
      break
    best = k
  return best


# ---------------------------------------------------------------------------------------------------------
# Runtime: precision, optimiser, checkpoint/resume (train/runtime.py)


def resolve_amp(amp: str, device: torch.device) -> torch.dtype | None:
  dtype = {"bf16": torch.bfloat16, "none": None}[amp]
  if dtype is not None and device.type != "cuda":
    raise ValueError("bf16 autocast is for CUDA runs only; local runs stay fp32")
  return dtype


def resolve_flag(value: str | bool, device: torch.device) -> bool:
  if isinstance(value, bool):
    return value
  return device.type == "cuda" if value == "auto" else value.lower() in ("1", "true", "yes")


def amp_ctx(device: torch.device, dtype: torch.dtype | None):
  return torch.autocast(device.type, dtype=dtype) if dtype is not None else contextlib.nullcontext()


def configure(device: torch.device, amp_dtype: torch.dtype | None) -> None:
  if device.type == "cuda":
    tf32 = amp_dtype is not None
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")


def maybe_compile(fn, enabled: bool):
  if not enabled or os.environ.get("TTC_NO_COMPILE") == "1":
    return fn
  return torch.compile(fn, dynamic=True)


def make_optimizer(params, lr: float, weight_decay: float, device: torch.device) -> torch.optim.Optimizer:
  kw = {"fused": True} if device.type == "cuda" else {}
  return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98), **kw)


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
  if device.type == "cuda":
    return {k: v.pin_memory().to(device, non_blocking=True) for k, v in batch.items()}
  return {k: v.to(device) for k, v in batch.items()}


def micro_batches(input_ids: torch.Tensor, labels: torch.Tensor, micro_tokens: int):
  """Split a batch along the batch dimension so each chunk holds about `micro_tokens` tokens."""
  n = 1 if micro_tokens <= 0 else max(1, -(-input_ids.numel() // micro_tokens))
  n = min(n, input_ids.shape[0])
  return list(zip(input_ids.chunk(n), labels.chunk(n)))


def rng_state(**np_rngs: np.random.Generator) -> dict:
  out = {"torch": torch.get_rng_state(), "np": {k: g.bit_generator.state for k, g in np_rngs.items()}}
  if torch.cuda.is_available():
    out["cuda"] = torch.cuda.get_rng_state_all()
  return out


def set_rng_state(state: dict, **np_rngs: np.random.Generator) -> None:
  # checkpoints are loaded with map_location=device; RNG states must be CPU byte tensors
  torch.set_rng_state(state["torch"].cpu())
  if "cuda" in state and torch.cuda.is_available():
    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
  for k, g in np_rngs.items():
    g.bit_generator.state = state["np"][k]


def open_log(path: Path, resume_step: int | None):
  """metrics.jsonl for appending; on resume, rows logged after the checkpoint (replayed) are dropped first."""
  if resume_step is None:
    return path.open("w")
  rows = path.read_text().splitlines() if path.exists() else []
  path.write_text("".join(r + "\n" for r in rows if json.loads(r)["step"] <= resume_step))
  return path.open("a")


class Checkpointer:
  def __init__(self, out_dir: Path, every_s: float, overwrite: bool = False):
    self.path = out_dir / "ckpt.pt"
    self.every_s = every_s
    self.overwrite = overwrite
    self.last = time.monotonic()

  def due(self) -> bool:
    return self.every_s > 0 and time.monotonic() - self.last >= self.every_s

  def save(self, state: dict) -> None:
    tmp = self.path.with_suffix(".tmp")
    if self.overwrite:
      self.path.unlink(missing_ok=True)
    torch.save(state, tmp)
    os.replace(tmp, self.path)
    self.last = time.monotonic()

  def load(self, device) -> dict | None:
    if not self.path.exists():
      return None
    return torch.load(self.path, map_location=device, weights_only=False)

  def clear(self) -> None:
    self.path.unlink(missing_ok=True)
    self.path.with_suffix(".tmp").unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------
# Model: decoder-only transformer, RoPE or NoPE, KV-cached greedy generation (models/transformer.py)


@dataclass(frozen=True)
class ModelConfig:
  vocab_size: int
  n_layers: int = 4
  d_model: int = 256
  n_heads: int = 4
  head_dim: int = 0  # 0: d_model // n_heads. Otherwise attention width is n_heads * head_dim, decoupled from d_model
  d_ff_mult: int = 4
  max_len: int = 4096
  pos: Literal["rope", "nope"] = "rope"
  dropout: float = 0.0
  n_unique: int = 0  # 0: n_layers distinct blocks (no looping)
  inject: bool = False

  @property
  def hd(self) -> int:
    return self.head_dim or self.d_model // self.n_heads


def _rope_cache(head_dim: int, max_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
  inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
  freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
  return freqs.cos(), freqs.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
  # x: (B, H, T, D); rotate pairs (even, odd)
  x1, x2 = x[..., 0::2], x[..., 1::2]
  out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
  return out.flatten(-2)


class Block(nn.Module):
  def __init__(self, cfg: ModelConfig):
    super().__init__()
    self.n_heads, self.hd = cfg.n_heads, cfg.hd
    self.dropout = cfg.dropout
    self.ln1 = nn.LayerNorm(cfg.d_model)
    self.qkv = nn.Linear(cfg.d_model, 3 * cfg.n_heads * cfg.hd, bias=False)
    self.proj = nn.Linear(cfg.n_heads * cfg.hd, cfg.d_model, bias=False)
    self.ln2 = nn.LayerNorm(cfg.d_model)
    self.mlp = nn.Sequential(
      nn.Linear(cfg.d_model, cfg.d_ff_mult * cfg.d_model, bias=False),
      nn.GELU(),
      nn.Linear(cfg.d_ff_mult * cfg.d_model, cfg.d_model, bias=False),
    )

  def forward(
    self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None, cache: dict | None = None
  ) -> torch.Tensor:
    """`cache` (generation only): a dict holding this application's keys and values. Empty on the prompt
    pass; afterwards x is one new position, which attends to every cached position."""
    b, t, _ = x.shape
    q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
    pos0 = cache["k"].shape[2] if cache else 0
    if rope is not None:
      cos, sin = rope[0][pos0 : pos0 + t], rope[1][pos0 : pos0 + t]
      q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
    if cache is not None:
      if cache:
        assert t == 1, "cached steps feed one position at a time"
        k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
      cache["k"], cache["v"] = k, v
    drop = self.dropout if self.training else 0.0
    att = F.scaled_dot_product_attention(q, k, v, is_causal=pos0 == 0, dropout_p=drop)
    x = x + self.proj(att.transpose(1, 2).reshape(b, t, self.n_heads * self.hd))
    return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
  def __init__(self, cfg: ModelConfig):
    super().__init__()
    assert cfg.head_dim or cfg.d_model % cfg.n_heads == 0
    self.cfg = cfg
    self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
    self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_unique or cfg.n_layers))
    self.depth = cfg.n_layers
    self.ln_f = nn.LayerNorm(cfg.d_model)
    self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    if cfg.pos == "rope":
      cos, sin = _rope_cache(cfg.hd, cfg.max_len)
      self.register_buffer("rope_cos", cos, persistent=False)
      self.register_buffer("rope_sin", sin, persistent=False)

  def forward(self, input_ids: torch.Tensor, return_hidden: bool = False):
    x = e = self.embed(input_ids)
    rope = (self.rope_cos, self.rope_sin) if self.cfg.pos == "rope" else None
    hidden, nb = [], len(self.blocks)
    for i in range(self.depth):
      if self.cfg.inject and i and i % nb == 0:
        x = x + e
      x = self.blocks[i % nb](x, rope)
      if return_hidden:
        hidden.append(x)
    logits = self.head(self.ln_f(x))
    return (logits, hidden) if return_hidden else logits

  @torch.no_grad()
  def greedy_extend(self, ids: torch.Tensor, n_new: int, n_cls: int) -> torch.Tensor:
    """Greedy generation of n_new tokens restricted to the first n_cls task tokens, with a KV cache per
    block application (so loops and stitched schedules, which reuse a block, keep separate caches).
    Identical to re-running forward() on the growing sequence (tests/strand_b/test_transformer.py)."""
    rope = (self.rope_cos, self.rope_sin) if self.cfg.pos == "rope" else None
    caches = [{} for _ in range(self.depth)]
    nb = len(self.blocks)

    def step(tok: torch.Tensor) -> torch.Tensor:
      x = e = self.embed(tok)
      for i in range(self.depth):
        if self.cfg.inject and i and i % nb == 0:
          x = x + e
        x = self.blocks[i % nb](x, rope, caches[i])
      return self.head(self.ln_f(x[:, -1]))[:, :n_cls].argmax(-1, keepdim=True)

    nxt = step(ids)
    out = [ids, nxt]
    for _ in range(n_new - 1):
      nxt = step(nxt)
      out.append(nxt)
    return torch.cat(out, dim=1)

  def loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = self(input_ids)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)

  def num_params(self) -> int:
    return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------------------------------------
# Tasks T3, T4, T6 and novelty splits (tasks/extrap.py)

FORMATS = ("direct", "cot", "cot_echo")
SPECIAL_NAMES = ("PAD", "BOS", "SEP", "QB", "EOS")


class ExtrapTask:
  name = ""
  n_cls = 0  # content tokens (ids [0, n_cls)); specials follow
  answer_len = 1
  splits: tuple[str, ...] = ("n1",)

  def special(self, s: str) -> int:
    return self.n_cls + SPECIAL_NAMES.index(s)

  @property
  def vocab_size(self) -> int:
    return self.n_cls + len(SPECIAL_NAMES)

  def sample(self, split: str, fmt: str, k: int, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(prompt (n, P), target (n, T)) at a fixed k. split: "train" or one of `splits`."""
    raise NotImplementedError

  def seq_len(self, fmt: str, k: int) -> int:
    p, t = self.sample("n1", fmt, k, 1, np.random.default_rng(0))
    return p.shape[1] + t.shape[1]


def _trace(xs: np.ndarray, ss: np.ndarray, fmt: str) -> np.ndarray:
  """Per-step trace tokens; xs and ss are (n, k, w) blocks (w tokens per input / state)."""
  n = xs.shape[0]
  if fmt == "direct":
    return np.zeros((n, 0), dtype=np.int64)
  if fmt == "cot":
    return ss.reshape(n, -1)
  return np.concatenate([xs, ss], axis=2).reshape(n, -1)


def _words_avoiding(rng, n: int, k: int, m: int, banned: np.ndarray) -> np.ndarray:
  """Symbol words over [0, m) with no adjacent pair (a, b) where banned[a, b] (a Markov chain over the rest)."""
  w = np.empty((n, k), dtype=np.int64)
  w[:, 0] = rng.integers(0, m, size=n)
  for i in range(1, k):
    allowed = ~banned[w[:, i - 1]]  # (n, m)
    u = rng.random((n, m)) * allowed
    w[:, i] = u.argmax(1)
  return w


def _words_using(rng, n: int, k: int, m: int, banned: np.ndarray) -> np.ndarray:
  """Words in which at least max(1, k // 4) adjacent pairs are held-out (banned) pairs (N3 test words)."""
  w = rng.integers(0, m, size=(n, k))
  if k < 2:
    return w
  pairs = np.argwhere(banned)
  need = max(1, k // 4)
  for r in range(n):
    starts = rng.choice(np.arange(0, k - 1, 2), size=min(need, (k) // 2), replace=False)
    for s in starts:
      w[r, s : s + 2] = pairs[rng.integers(len(pairs))]
  return w


def _heldout_pairs(m: int, seed: int) -> np.ndarray:
  """A quarter of the ordered symbol pairs (a != b), fixed per task instance; banned[a, b] = held out."""
  rng = np.random.default_rng(seed)
  banned = np.zeros((m, m), dtype=bool)
  off = [(a, b) for a in range(m) for b in range(m) if a != b]
  for i in rng.choice(len(off), size=len(off) // 4, replace=False):
    banned[off[i]] = True
  return banned


class StateMachine(ExtrapTask):
  """T4. Content tokens: states [0, S), then symbols [S, S + M)."""

  name = "T4"
  splits = ("n1", "n3", "n4")

  def __init__(self, n_states: int = 6, n_symbols: int = 4, control_frac: float = 0.0, pair_seed: int = 7):
    self.S, self.M, self.control_frac = n_states, n_symbols, control_frac
    self.n_cls = n_states + n_symbols
    self.banned = _heldout_pairs(n_symbols, pair_seed)

  def sample(self, split, fmt, k, n, rng):
    S, M = self.S, self.M
    rules = np.argsort(rng.random((n, M, S)), axis=2)  # rules[i, a] is a permutation of the states
    words = (_words_using if split == "n3" else _words_avoiding)(rng, n, k, M, self.banned)
    q0 = rng.integers(0, S, size=n)
    states = np.empty((n, k), dtype=np.int64)
    q, rows = q0.copy(), np.arange(n)
    for i in range(k):
      q = rules[rows, words[:, i], q]
      states[:, i] = q
    backward = np.zeros(n, dtype=bool)
    if split == "n4":
      backward[:] = True
    elif split == "train" and self.control_frac > 0:
      backward = rng.random(n) < self.control_frac
    # rule block: for each symbol a and state s, the triple (a, s, rules[a, s])
    a_idx, s_idx = np.meshgrid(np.arange(M), np.arange(S), indexing="ij")
    triples = np.stack([np.broadcast_to(S + a_idx, (n, M, S)), np.broadcast_to(s_idx, (n, M, S)), rules], axis=3)
    rule_tok = triples.reshape(n, -1)
    bos, sep, qb, eos = (self.special(s) for s in ("BOS", "SEP", "QB", "EOS"))
    anchor = np.where(backward, states[:, -1], q0)  # forward: start state; backward: end state
    marker = np.where(backward, qb, sep)
    prompt = np.concatenate([np.full((n, 1), bos), rule_tok, anchor[:, None], S + words, marker[:, None]], axis=1)
    # forward trace q_1 .. q_k (answer q_k); backward trace q_{k-1} .. q_0 (answer q_0), symbols in reverse
    fwd_x, fwd_s = (S + words)[:, :, None], states[:, :, None]
    all_q = np.concatenate([q0[:, None], states], axis=1)
    bwd_x, bwd_s = (S + words[:, ::-1])[:, :, None], all_q[:, :-1][:, ::-1][:, :, None]
    xs = np.where(backward[:, None, None], bwd_x, fwd_x)
    ss = np.where(backward[:, None, None], bwd_s, fwd_s)
    answer = np.where(backward, q0, states[:, -1])
    tail = [answer[:, None]] if fmt == "direct" else []
    target = np.concatenate([_trace(xs, ss, fmt), *tail, np.full((n, 1), eos)], axis=1)
    return prompt, target


class KHop(ExtrapTask):
  """T3. Content tokens: entities [0, E), then relations [E, E + R)."""

  name = "T3"
  splits = ("n1", "n3", "n4")

  def __init__(
    self, n_entities: int = 64, n_relations: int = 8, control_frac: float = 0.0, world_seed: int = 0, pair_seed: int = 7
  ):
    self.E, self.R, self.control_frac = n_entities, n_relations, control_frac
    self.n_cls = n_entities + n_relations
    w = np.random.default_rng(world_seed)
    self.rel = np.stack([w.permutation(n_entities) for _ in range(n_relations)])  # rel[r, e] = e'
    self.inv = np.argsort(self.rel, axis=1)
    self.banned = _heldout_pairs(n_relations, pair_seed)

  def facts(self, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Fact documents: prompt BOS e r, target e' EOS (every fact appears in training, never as a query)."""
    e, r = rng.integers(0, self.E, size=n), rng.integers(0, self.R, size=n)
    prompt = np.stack([np.full(n, self.special("BOS")), e, self.E + r], axis=1)
    return prompt, np.stack([self.rel[r, e], np.full(n, self.special("EOS"))], axis=1)

  def sample(self, split, fmt, k, n, rng):
    E = self.E
    rels = (_words_using if split == "n3" else _words_avoiding)(rng, n, k, self.R, self.banned)
    e0 = rng.integers(0, E, size=n)
    path = np.empty((n, k), dtype=np.int64)
    e = e0.copy()
    for i in range(k):
      e = self.rel[rels[:, i], e]
      path[:, i] = e
    backward = np.zeros(n, dtype=bool)
    if split == "n4":
      backward[:] = True
    elif split == "train" and self.control_frac > 0:
      backward = rng.random(n) < self.control_frac
    bos, sep, qb, eos = (self.special(s) for s in ("BOS", "SEP", "QB", "EOS"))
    anchor = np.where(backward, path[:, -1], e0)
    marker = np.where(backward, qb, sep)
    prompt = np.concatenate([np.full((n, 1), bos), anchor[:, None], E + rels, marker[:, None]], axis=1)
    all_e = np.concatenate([e0[:, None], path], axis=1)
    xs = np.where(backward[:, None, None], (E + rels[:, ::-1])[:, :, None], (E + rels)[:, :, None])
    ss = np.where(backward[:, None, None], all_e[:, :-1][:, ::-1][:, :, None], path[:, :, None])
    answer = np.where(backward, e0, path[:, -1])
    tail = [answer[:, None]] if fmt == "direct" else []
    target = np.concatenate([_trace(xs, ss, fmt), *tail, np.full((n, 1), eos)], axis=1)
    return prompt, target


def _closure(gens: list[tuple[int, ...]]) -> np.ndarray:
  ident = tuple(range(7))
  seen, frontier = {ident}, [ident]
  while frontier:
    nxt = []
    for a in frontier:
      for g in gens:
        c = tuple(g[a[p]] for p in range(7))  # a then g
        if c not in seen:
          seen.add(c)
          nxt.append(c)
    frontier = nxt
  return np.array(sorted(seen), dtype=np.int64)


def _fano_group() -> np.ndarray:
  lines = {frozenset(((i) % 7, (i + 1) % 7, (i + 3) % 7)) for i in range(7)}
  keep = [p for p in permutations(range(7)) if {frozenset(p[x] for x in ln) for ln in lines} == lines]
  return np.array(keep, dtype=np.int64)


def _cycles(*cs: tuple[int, ...]) -> tuple[int, ...]:
  p = list(range(7))
  for c in cs:
    for i, x in enumerate(c):
      p[x] = c[(i + 1) % len(c)]
  return tuple(p)


T6_GROUPS = {
  "Z12": lambda: _closure([_cycles((0, 1, 2), (3, 4, 5, 6))]),
  "S4": lambda: _closure([_cycles((0, 1)), _cycles((0, 1, 2, 3))]),
  "AGL17": lambda: _closure([tuple((x + 1) % 7 for x in range(7)), tuple((3 * x) % 7 for x in range(7))]),
  "A5": lambda: _closure([_cycles((0, 1, 2)), _cycles((0, 1, 2, 3, 4))]),
  "PSL27": _fano_group,
}
T6_ORDERS = {"Z12": 12, "S4": 24, "AGL17": 42, "A5": 60, "PSL27": 168}


class PermTransfer(ExtrapTask):
  """T6. Content tokens: the 7 points. An element is its image tuple (p(0), .., p(6)); a * b = a then b."""

  name = "T6"
  n_cls = 7
  answer_len = 7
  train_groups = ("Z12", "S4", "AGL17")
  splits = ("Z12", "S4", "AGL17", "A5", "PSL27")

  def __init__(self, control_frac: float = 0.0):
    self.control_frac = control_frac

  @cached_property
  def elems(self) -> dict[str, np.ndarray]:
    return {g: f() for g, f in T6_GROUPS.items()}

  def sample(self, split, fmt, k, n, rng):
    if split in ("train", "n1"):
      gi = rng.integers(0, len(self.train_groups), size=n)
      names = np.array(self.train_groups)[gi]
      if split == "train" and self.control_frac > 0:
        names = np.where(rng.random(n) < self.control_frac, "A5", names)
    else:
      names = np.full(n, split)
    words = np.empty((n, k, 7), dtype=np.int64)
    for g in np.unique(names):
      rows = np.flatnonzero(names == g)
      el = self.elems[str(g)]
      words[rows] = el[rng.integers(0, len(el), size=(len(rows), k))]
    states = np.empty_like(words)
    s = np.broadcast_to(np.arange(7), (n, 7)).copy()
    for i in range(k):
      s = np.take_along_axis(words[:, i], s, axis=1)  # (s then x)[p] = x[s[p]]
      states[:, i] = s
    bos, sep, eos = (self.special(t) for t in ("BOS", "SEP", "EOS"))
    prompt = np.concatenate([np.full((n, 1), bos), words.reshape(n, -1), np.full((n, 1), sep)], axis=1)
    tail = [states[:, -1]] if fmt == "direct" else []
    target = np.concatenate([_trace(words, states, fmt), *tail, np.full((n, 1), eos)], axis=1)
    return prompt, target


def get_task(name: str, **kw) -> ExtrapTask:
  return {"T3": KHop, "T4": StateMachine, "T6": PermTransfer}[name](**kw)


# ---------------------------------------------------------------------------------------------------------
# Trainer: curriculum, plateau / lr-drop stopping, final eval per split (train/extrap_trainer.py)


@dataclass
class ExtrapConfig:
  task: str = "T4"  # T3 | T4 | T6
  fmt: str = "cot"
  n_layers: int = 4
  d_model: int = 128
  n_heads: int = 2
  pos: str = "rope"
  k_train_max: int = 32
  control_frac: float = 0.0  # N4 positive control (T3/T4: backward queries; T6: A5 words) in training
  fact_frac: float = 0.25  # T3: share of each batch that is fact documents
  n_entities: int = 64  # T3
  n_relations: int = 8  # T3
  world_seed: int = 0  # T3: the fact world (fixed across seeds, so seeds vary training only)
  n_states: int = 6  # T4
  n_symbols: int = 4  # T4
  curriculum: bool = True
  k_start: int = 2
  curriculum_threshold: float = 0.95
  curriculum_growth: float = 1.5
  stage_patience: int = 6000
  lr_drops: int = 2
  lr_drop_factor: float = 0.2
  lr_drop_patience: int = 3000
  steps: int = 80000
  tokens_per_batch: int = 32768
  lr: float = 1e-3
  lr_schedule: str = "constant"
  weight_decay: float = 0.01
  warmup: int = 200
  grad_clip: float = 1.0
  eval_every: int = 500
  eval_n: int = 512
  eval_ks: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 6, 8, 12, 16, 24, 32])
  n2_factors: list[float] = field(default_factory=lambda: [1.5, 2.0])
  seed: int = 0
  run_name: str = ""
  amp: str = "none"
  compile: str = "auto"
  micro_batch_tokens: int = 0
  ckpt_every_s: float = 900.0
  ckpt_overwrite: bool = False
  max_time_s: float = 0.0
  max_tokens: float = 0.0
  save_model: bool = True

  def name(self) -> str:
    ctl = f"_ctl{self.control_frac:g}" if self.control_frac else ""
    amp = "_bf16" if self.amp == "bf16" else ""
    return self.run_name or (
      f"{self.task}_{self.fmt}_L{self.n_layers}_d{self.d_model}_{self.pos}_k{self.k_train_max}{ctl}_s{self.seed}{amp}"
    )

  def make_task(self) -> ExtrapTask:
    if self.task == "T3":
      return get_task(
        "T3",
        n_entities=self.n_entities,
        n_relations=self.n_relations,
        control_frac=self.control_frac,
        world_seed=self.world_seed,
      )
    if self.task == "T4":
      return get_task("T4", n_states=self.n_states, n_symbols=self.n_symbols, control_frac=self.control_frac)
    return get_task("T6", control_frac=self.control_frac)


def sample_train(task: ExtrapTask, cfg: ExtrapConfig, k_cur: int, rng) -> dict[str, torch.Tensor]:
  """A padded batch of about tokens_per_batch tokens, lengths uniform in [1, k_cur] (T3: plus fact documents)."""
  seq = task.seq_len(cfg.fmt, k_cur)
  b = max(8, cfg.tokens_per_batch // seq)
  parts = []
  n_fact = int(round(b * cfg.fact_frac)) if isinstance(task, KHop) else 0
  if n_fact:
    parts.append(task.facts(n_fact, rng))
  ks = rng.integers(1, k_cur + 1, size=b - n_fact)
  for k in np.unique(ks):
    parts.append(task.sample("train", cfg.fmt, int(k), int((ks == k).sum()), rng))
  width = max(p.shape[1] + t.shape[1] for p, t in parts)
  pad = task.special("PAD")
  ids = np.full((b, width), pad, dtype=np.int64)
  labels = np.full((b, width), -100, dtype=np.int64)
  r = 0
  for p, t in parts:
    n, P, T = len(p), p.shape[1], t.shape[1]
    ids[r : r + n, :P], ids[r : r + n, P : P + T] = p, t
    labels[r : r + n, P - 1 : P + T - 1] = t  # position j predicts token j + 1
    r += n
  return {"input_ids": torch.from_numpy(ids), "labels": torch.from_numpy(labels)}


@torch.no_grad()
def accuracy(
  model, task: ExtrapTask, split: str, fmt: str, k: int, n: int, rng, device, batch_size: int = 256
) -> float:
  model.eval()
  prompt, target = task.sample(split, fmt, k, n, rng)
  a = task.answer_len
  want = target[:, -1 - a : -1]
  correct = 0
  for i in range(0, n, batch_size):
    ids = torch.tensor(prompt[i : i + batch_size], device=device)
    out = model.greedy_extend(ids, target.shape[1] - 1, task.n_cls)[:, -a:].cpu().numpy()
    correct += int((out == want[i : i + batch_size]).all(1).sum())
  model.train()
  return correct / n


@torch.no_grad()
def fact_recall(model, task: KHop, n: int, rng, device) -> float:
  model.eval()
  p, t = task.facts(n, rng)
  pred = model(torch.tensor(p, device=device))[:, -1, : task.n_cls].argmax(-1).cpu().numpy()
  model.train()
  return float((pred == t[:, 0]).mean())


def train(cfg: ExtrapConfig, device=None, out_dir: Path | None = None) -> dict:
  seed_everything(cfg.seed)
  device = torch.device(device) if device is not None else get_device()
  amp = resolve_amp(cfg.amp, device)
  configure(device, amp)
  task = cfg.make_task()
  k_long = max(cfg.k_train_max, *cfg.eval_ks)
  k_long = math.ceil(k_long * max(cfg.n2_factors, default=1.0))
  model_cfg = ModelConfig(
    vocab_size=task.vocab_size,
    n_layers=cfg.n_layers,
    d_model=cfg.d_model,
    n_heads=cfg.n_heads,
    max_len=task.seq_len(cfg.fmt, k_long) + 8,
    pos=cfg.pos,  # ty:ignore
  )
  model = Transformer(model_cfg).to(device)
  opt = make_optimizer(model.parameters(), cfg.lr, cfg.weight_decay, device)
  loss_fn = maybe_compile(model.loss, resolve_flag(cfg.compile, device))
  rng = np.random.default_rng(cfg.seed)

  out_dir = out_dir or Path("runs") / cfg.name()
  out_dir.mkdir(parents=True, exist_ok=True)
  ckpt = Checkpointer(out_dir, cfg.ckpt_every_s, cfg.ckpt_overwrite)
  k_cur = cfg.k_start if cfg.curriculum else cfg.k_train_max
  last_advance, stop_reason, lr_scale, drops_used, start, elapsed0, tokens = 0, "budget", 1.0, 0, 0, 0.0, 0
  state = ckpt.load(device)
  if state is not None:
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    set_rng_state(state["rng"], rng=rng)
    k_cur, last_advance, lr_scale, drops_used = state["k_cur"], state["last_advance"], state["lr_scale"], state["drops"]
    start, elapsed0, tokens = state["step"], state["elapsed"], state["tokens"]
    print(json.dumps({"resumed": str(out_dir), "step": start, "k_cur": k_cur}), flush=True)
  else:
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "params": model.num_params()}, indent=2))
  log = open_log(out_dir / "metrics.jsonl", start if state is not None else None)

  def ev(split: str, k: int, seed) -> float:
    with amp_ctx(device, amp):
      return accuracy(model, task, split, cfg.fmt, k, cfg.eval_n, np.random.default_rng(seed), device)

  t0 = time.perf_counter() - elapsed0
  step = start - 1
  for step in range(start, cfg.steps):
    for g in opt.param_groups:
      g["lr"] = lr_at(step, cfg) * lr_scale  # ty:ignore
    batch = to_device(sample_train(task, cfg, k_cur, rng), device)
    tokens += batch["input_ids"].numel()
    chunks = micro_batches(batch["input_ids"], batch["labels"], cfg.micro_batch_tokens)
    for ids, labels in chunks:
      with amp_ctx(device, amp):
        loss = loss_fn(ids, labels) / len(chunks)
      loss.backward()
    loss = loss * len(chunks)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    opt.step()
    opt.zero_grad(set_to_none=True)

    if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
      ks = [k for k in cfg.eval_ks if k <= min(cfg.k_train_max, 2 * k_cur)]
      curve = {k: ev("train", k, [10_000 + step, k]) for k in ks}
      row = {
        "step": step + 1,
        "loss": loss.item(),
        "k_cur": k_cur,
        "lr": round(lr_at(step, cfg) * lr_scale, 7),  # ty:ignore
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "acc": curve,
        "k_star": k_star(curve),
      }
      log.write(json.dumps(row) + "\n")
      log.flush()
      print(json.dumps(row), flush=True)
      if ev("train", k_cur, step) >= cfg.curriculum_threshold:
        if k_cur >= cfg.k_train_max:
          stop_reason = "complete"
          break
        k_cur = min(cfg.k_train_max, math.ceil(k_cur * cfg.curriculum_growth))
        last_advance, lr_scale, drops_used = step, 1.0, 0
      elif step - last_advance >= cfg.stage_patience + drops_used * cfg.lr_drop_patience:
        if drops_used == cfg.lr_drops:
          stop_reason = "plateau"
          break
        drops_used += 1
        lr_scale *= cfg.lr_drop_factor
      if cfg.max_time_s and time.perf_counter() - t0 >= cfg.max_time_s:
        stop_reason = "time"
        break
      if cfg.max_tokens and tokens >= cfg.max_tokens:
        stop_reason = "tokens"
        break
      if ckpt.due():
        ckpt.save({
          "model": model.state_dict(),
          "opt": opt.state_dict(),
          "rng": rng_state(rng=rng),
          "step": step + 1,
          "k_cur": k_cur,
          "last_advance": last_advance,
          "lr_scale": lr_scale,
          "drops": drops_used,
          "elapsed": time.perf_counter() - t0,
          "tokens": tokens,
        })

  n2 = sorted({math.ceil(k_cur * f) for f in cfg.n2_factors} - set(cfg.eval_ks))
  ks = sorted({k for k in cfg.eval_ks if k <= cfg.k_train_max} | set(n2))
  splits = ("train", *task.splits)
  acc = {s: {k: ev(s, k, [999_999, k]) for k in ks} for s in splits}
  ref = acc.get("n1") or acc["train"]
  final = {
    "acc": acc,
    "k_star": {s: k_star({k: a for k, a in c.items() if k <= cfg.k_train_max}) for s, c in acc.items()},
    "retention": {s: {k: (round(a / ref[k], 4) if ref[k] > 0 else None) for k, a in c.items()} for s, c in acc.items()},
    "n2_ks": n2,
    "name": cfg.name(),
    "params": model.num_params(),
    "train_s": round(time.perf_counter() - t0, 1),
    "steps_run": step + 1,
    "tokens": tokens,
    "stop_reason": stop_reason,
    "k_cur_final": k_cur,
  }
  if isinstance(task, KHop):
    final["fact_recall"] = fact_recall(model, task, cfg.eval_n, np.random.default_rng(999_999), device)
  if cfg.save_model:
    torch.save(
      {"model_cfg": asdict(model_cfg), "state_dict": model.state_dict(), "extrap_cfg": asdict(cfg)},
      out_dir / "model.pt",
    )
  (out_dir / "final.json").write_text(json.dumps(final, indent=2))
  ckpt.clear()
  log.close()
  return final


# ---------------------------------------------------------------------------------------------------------
# Grids (the repo's configs/strand_b/bc6_pilot.yaml, remote/bc6a_strategy.yaml, remote/bc6c_t6.yaml)

L8 = {"n_layers": 8, "d_model": 128, "n_heads": 2, "k_train_max": 32, "tokens_per_batch": 16384, "eval_every": 1000}
GRIDS = {
  # learnability pilot: does each task train at all (k* > 2 on the training distribution) within 20k steps?
  "pilot": (
    {**L8, "pos": "rope", "steps": 20000, "eval_n": 256},
    [{"seed": [0], "task": ["T4", "T3", "T6"], "fmt": ["direct", "cot_echo"]}],
  ),
  # (c) complexity transfer; positive control 1% A5 words. Rule: CoT retention on A5/PSL27 >= 0.8 x
  # in-distribution accuracy at k <= 16 and D retention <= 0.5 (after k = 1 accuracy >= 0.99 on every test group)
  "bc6c": (
    {**L8, "task": "T6", "steps": 80000, "eval_n": 512, "max_time_s": 14400},
    [
      {"seed": [0, 1, 2], "fmt": ["direct", "cot", "cot_echo"], "pos": ["rope", "nope"]},
      {"seed": [0], "fmt": ["direct", "cot", "cot_echo"], "pos": ["rope"], "control_frac": [0.01]},
    ],
  ),
  # (a) strategy novelty; positive control 5% backward queries. Rule: H_A falsified if CoT retention minus
  # D retention at N4 > 0 (95% CI excluding 0) under both positional encodings
  "bc6a": (
    {**L8, "steps": 80000, "eval_n": 512, "max_time_s": 14400},
    [
      {"seed": [0, 1, 2], "task": ["T4", "T3"], "fmt": ["direct", "cot", "cot_echo"], "pos": ["rope", "nope"]},
      {
        "seed": [0],
        "task": ["T4", "T3"],
        "fmt": ["direct", "cot", "cot_echo"],
        "pos": ["rope"],
        "control_frac": [0.05],
      },
    ],
  ),
}


def grid_cells(name: str) -> list[ExtrapConfig]:
  base, grids = GRIDS[name]
  out = []
  for g in grids:
    keys = list(g)
    out += [ExtrapConfig(**{**base, **dict(zip(keys, v))}) for v in itertools.product(*(g[k] for k in keys))]
  return sorted(out, key=lambda c: c.seed)  # a full seed-0 replicate first


def claim(cell_dir: Path) -> bool:
  cell_dir.mkdir(parents=True, exist_ok=True)
  try:
    fd = os.open(cell_dir / ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
  except FileExistsError:
    return False
  os.write(fd, json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "t": time.time()}).encode())
  os.close(fd)
  return True


def run_grid(name: str, out: Path, device) -> int:
  root = out / name
  todo = [c for c in grid_cells(name) if not (root / c.name() / "final.json").exists()]
  print(f"{len(todo)} cells to run under {root}", flush=True)
  failed = 0
  for i, c in enumerate(todo, 1):
    d = root / c.name()
    if (d / "final.json").exists() or not claim(d):
      continue
    print(f"[{i}/{len(todo)}] {c.name()}", flush=True)
    try:
      f = train(c, device=device, out_dir=d)
      print(json.dumps({"name": f["name"], "k_star": f["k_star"], "stop": f["stop_reason"]}), flush=True)
    except Exception:
      failed += 1
      (d / "failed.json").write_text(json.dumps({"t": time.time(), "error": traceback.format_exc()}))
      print(f"FAILED {c.name()}\n{traceback.format_exc()}", flush=True)
    finally:
      (d / ".lock").unlink(missing_ok=True)
  return failed


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--grid", choices=sorted(GRIDS), default=None)
  ap.add_argument("--out", type=Path, default=Path("runs"))
  ap.add_argument("--device", default=None)
  ap.add_argument("--list", action="store_true", help="print the grid's cells and exit")
  for f, default in asdict(ExtrapConfig()).items():
    flag = "--" + f.replace("_", "-")
    if isinstance(default, bool):
      ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
    elif isinstance(default, list):
      ap.add_argument(flag, type=type(default[0]), nargs="+", default=default)
    else:
      ap.add_argument(flag, type=type(default), default=default)
  args = vars(ap.parse_args())
  grid, out, dev, lst = args.pop("grid"), args.pop("out"), args.pop("device"), args.pop("list")
  if lst:
    for c in grid_cells(grid):
      print(c.name())
    return
  device = get_device(dev)
  print(f"device: {device}", flush=True)
  if grid:
    raise SystemExit(1 if run_grid(grid, out, device) else 0)
  cfg = ExtrapConfig(**args)
  print(json.dumps(train(cfg, device=device, out_dir=out / "single" / cfg.name()), indent=2))


if __name__ == "__main__":
  main()
