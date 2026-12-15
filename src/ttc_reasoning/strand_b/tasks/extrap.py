"""B-C6 extrapolation tasks (strand_b_proposal.md sections 4.2 and 7.5): T3, T4 and T6 behind one interface.

Every task builds fixed-k batches of (prompt, target) token arrays. The prompt ends with the query marker
(SEP, or QB for a backward query); the target is the written trace (CoT formats) or nothing, then the
answer (`answer_len` tokens), then EOS. Content tokens come first in the vocabulary (`n_cls` of them) and
specials after, so greedy generation restricted to the first n_cls tokens can write every trace and answer.

Formats: direct (answer only), cot (one state per step), cot_echo (the step's input, then the state).

Novelty levels (fixed before any run, section 4.2):
  N1  a new instance from the training distribution            split "n1"
  N2  longer than training                                     any split at k > the trained length
  N3  unseen combinations of seen relations: every word uses at least k/4 adjacent symbol pairs that never
      occur adjacently in training                             split "n3"
  N4  a strategy absent from all training traces: a backward query (given the end, find the start), where
      every training trace chains forward                      split "n4"
  N4c T6 only: a complexity class absent from training         splits "A5", "PSL27"
      (with short_frac > 0 also split "S7": long words over all of S7)

The N4 positive control (`control_frac`) puts that fraction of backward queries into training (T3, T4); in
T6 it puts that fraction of A5 words into training.

T3  k-hop composition over facts learned from separate documents. A world of E entities and R relations,
    each relation a random permutation of the entities (fixed by `world_seed`). Fact documents
    "BOS e r e' EOS" are mixed into training (`fact_frac`); queries "BOS e r_1 .. r_k SEP" ask for the end
    entity, so the facts must be retrieved from the weights and composed. Backward: "BOS e_end r_1 .. r_k QB"
    asks for the start entity; its trace walks the path backwards through inverse facts.
T4  a counterfactual state machine with the rules in context. Each instance draws fresh transition rules
    (each input symbol permutes S states) and writes them in the prompt as (symbol, state, next state)
    triples, then a start state and k symbols. Contamination-free by construction. Backward: the prompt
    gives the end state; the answer is the start state.
T6  permutation transfer. Every element of S7 is written as its 7 images (7 tokens), so composing two
    elements is the same operation in every subgroup. Training words come from the solvable subgroups Z12,
    S4 (on points 0-3) and AGL(1,7); test words from A5 (on points 0-4) and PSL(2,7) (on the 7 points of the
    Fano plane), whose word problems have no constant-depth shortcut. Single-step accuracy on every test
    group (k = 1) is reported before transfer is scored (the parsing-burden check, section 9).
"""

from functools import cached_property
from itertools import permutations

import numpy as np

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

  def __init__(self, control_frac: float = 0.0, short_frac: float = 0.0, short_k: int = 2):
    self.control_frac = control_frac
    # Step-rule teaching (6 Dec): `short_frac` of each training batch is words of length 1..short_k drawn
    # uniformly from all of S7, so the per-point composition rule is learned for every element while long words
    # still come only from the solvable subgroups. Without it the k = 1 parsing check fails (test-group accuracy
    # at k = 1 equals the share of test elements that also lie in a training subgroup: 12/60 and 21/168).
    self.short_frac, self.short_k = short_frac, short_k
    if short_frac > 0:
      self.splits = (*type(self).splits, "S7")

  @cached_property
  def elems(self) -> dict[str, np.ndarray]:
    return {g: f() for g, f in T6_GROUPS.items()} | {"S7": np.array(list(permutations(range(7))), dtype=np.int64)}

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
