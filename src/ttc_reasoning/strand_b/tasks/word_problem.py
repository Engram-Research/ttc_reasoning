"""T1/T2 word-problem sequences in three output formats.

Vocabulary: group element ids occupy [0, order). Special tokens follow. All groups used together
must share `order` so that A5 and Z60 runs see identical vocabularies and answer spaces.

Formats (loss is applied only to positions after SEP, except dense):
  direct:   BOS x_1 .. x_k SEP y EOS
  cot:      BOS x_1 .. x_k SEP s_1 .. s_k EOS            (s_k == y, one running-state token per step)
  cot_echo: BOS x_1 .. x_k SEP x_1 s_1 .. x_k s_k EOS    (each input echoed before its state)
  filler:   BOS x_1 .. x_k SEP FILL*k y EOS             (as many positions as CoT, no state fed back)
  dense:    the direct sequence, plus the running product s_t as the label at every input position x_t
            (Li et al. 2024 "hint"; He et al. 2026 dense supervision). One forward pass, scored as direct.
Controls for "longer supervised output" vs "state written and read back":
  fill_states: BOS x_1 .. x_k SEP FILL*k EOS     with the labels of cot (s_1 .. s_k EOS). Same length, same loss
            positions and targets as cot; the inputs after SEP are FILL, so no state is fed back.
  copy:     BOS x_1 .. x_k SEP x_1 .. x_k y EOS  (long supervised output without intermediate states)
  think_echo: BOS x_1 .. x_k SEP FILL x_1 s_1 .. x_k s_k EOS  (cot_echo behind a FILL tag that is given, not
            predicted; with `direct` it makes the two modes of train/both.py)

cot_echo is a nuisance factor. In cot, producing s_i requires fetching x_i from k+1 positions back,
a k-dependent retrieval that is hard at low depth and is not the serial composition under test. In
cot_echo the retrieval becomes a copy step and the composition s_i = s_{i-1} * x_i is local.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from ttc_reasoning.strand_b.tasks.groups import Group

Format = Literal["direct", "cot", "cot_echo", "filler", "dense", "fill_states", "copy", "think_echo"]
SPECIALS = ("PAD", "BOS", "SEP", "EOS", "FILL")


@dataclass(frozen=True)
class Vocab:
  order: int

  def special(self, name: str) -> int:
    return self.order + SPECIALS.index(name)

  @property
  def size(self) -> int:
    return self.order + len(SPECIALS)

  @property
  def pad(self) -> int:
    return self.special("PAD")


def encode(word: np.ndarray, group: Group, fmt: Format, vocab: Vocab) -> tuple[list[int], int]:
  """Return (token ids, index of the first supervised position)."""
  bos, sep, eos, fill = (vocab.special(s) for s in ("BOS", "SEP", "EOS", "FILL"))
  states = group.prefix_products(word)
  prompt = [bos, *word.tolist(), sep]
  if fmt in ("direct", "dense"):  # dense differs only in its labels (sample_batch, sample_batch_fast)
    target = [int(states[-1]), eos]
  elif fmt == "cot":
    target = [*states.tolist(), eos]
  elif fmt == "cot_echo":
    target = [t for pair in zip(word.tolist(), states.tolist()) for t in pair] + [eos]
  elif fmt == "filler":
    target = [fill] * len(word) + [int(states[-1]), eos]
  elif fmt == "fill_states":  # labels: the cot targets (sample_batch, sample_batch_fast)
    target = [fill] * len(word) + [eos]
  elif fmt == "copy":
    target = [*word.tolist(), int(states[-1]), eos]
  elif fmt == "think_echo":
    prompt = [*prompt, fill]
    target = [t for pair in zip(word.tolist(), states.tolist()) for t in pair] + [eos]
  else:
    raise ValueError(fmt)
  return prompt + target, len(prompt)


def encode_dint(word: np.ndarray, group: Group, parent: Format, removed: int, vocab: Vocab) -> tuple[list[int], int]:
  """Stepwise-internalisation sequence: the parent CoT format with its first `removed` steps deleted.

  cot loses s_1..s_m, cot_echo loses the pairs (x_i, s_i) for i <= m. Once all steps are removed the
  sequence is the direct format, so a fully internalised model is scored as a direct one.
  """
  if removed >= len(word):
    return encode(word, group, "direct", vocab)
  ids, start = encode(word, group, parent, vocab)
  per_step = {"cot": 1, "cot_echo": 2}[parent]
  return ids[:start] + ids[start + per_step * removed :], start


def sample_batch(
  group: Group,
  fmt: Format,
  batch_size: int,
  k_min: int,
  k_max: int,
  rng: np.random.Generator,
  removed: int | None = None,
  smooth_lambda: float = 0.0,
) -> dict[str, torch.Tensor]:
  """Sample a padded batch. Lengths k are uniform in [k_min, k_max].

  With `removed`, `fmt` is a CoT parent and sequences come from `encode_dint`. `smooth_lambda` > 0
  adds a per-sample extra removal o with P(o) proportional to exp(-lambda * o) (removal smoothing).

  Returns input_ids, labels (-100 where unsupervised) and answer (the final group element).
  """
  vocab = Vocab(group.order)
  seqs, starts, answers, words = [], [], [], []
  for _ in range(batch_size):
    k = int(rng.integers(k_min, k_max + 1))
    word = rng.integers(0, group.order, size=k)
    if removed is None:
      ids, start = encode(word, group, fmt, vocab)
    else:
      extra = int(rng.geometric(1 - np.exp(-smooth_lambda))) - 1 if smooth_lambda > 0 else 0
      ids, start = encode_dint(word, group, fmt, removed + extra, vocab)
    seqs.append(ids)
    starts.append(start)
    answers.append(int(group.prefix_products(word)[-1]))
    if fmt in ("dense", "fill_states"):
      words.append(group.prefix_products(word))
  width = max(len(s) for s in seqs)
  input_ids = torch.full((batch_size, width), vocab.pad, dtype=torch.long)
  labels = torch.full((batch_size, width), -100, dtype=torch.long)
  for i, (ids, start) in enumerate(zip(seqs, starts)):
    t = torch.tensor(ids)
    input_ids[i, : len(ids)] = t
    # next-token labels: position j predicts token j+1
    labels[i, start - 1 : len(ids) - 1] = t[start:]
    if fmt == "dense":  # position t holds x_t and is trained on s_t
      labels[i, 1 : len(words[i]) + 1] = torch.from_numpy(words[i])
    elif fmt == "fill_states":  # SEP predicts s_1, the t-th FILL predicts s_{t+1}
      labels[i, start - 1 : start - 1 + len(words[i])] = torch.from_numpy(words[i])
  return {"input_ids": input_ids, "labels": labels, "answer": torch.tensor(answers)}


def sample_batch_fast(
  group: Group, fmt: Format, batch_size: int, k_min: int, k_max: int, rng: np.random.Generator
) -> dict[str, torch.Tensor]:
  """Vectorised `sample_batch` without D-int removal: same sequence formats and distribution, one numpy
  pass per position instead of a Python loop per sample. The random stream differs from `sample_batch`,
  so a run uses one sampler throughout (TrainConfig.fast_data)."""
  vocab = Vocab(group.order)
  bos, sep, eos, fill, pad = (vocab.special(s) for s in ("BOS", "SEP", "EOS", "FILL", "PAD"))
  ks = rng.integers(k_min, k_max + 1, size=batch_size)
  kmax = int(ks.max())
  words = rng.integers(0, group.order, size=(batch_size, kmax))
  valid = np.arange(kmax)[None, :] < ks[:, None]
  states = np.empty_like(words)
  s = np.full(batch_size, group.identity)
  for i in range(kmax):
    s = np.where(valid[:, i], group.table[s, words[:, i]], s)
    states[:, i] = s
  answer = s
  rows = np.arange(batch_size)
  per_step = {"direct": 0, "dense": 0, "cot": 1, "cot_echo": 2, "filler": 1, "fill_states": 1, "copy": 1, "think_echo": 2}[fmt]
  tag = int(fmt == "think_echo")
  lens = ks + 2 + tag + per_step * ks + (1 if fmt in ("direct", "filler", "dense", "copy") else 0) + 1
  width = int(lens.max())
  ids = np.full((batch_size, width), pad, dtype=np.int64)
  ids[:, 0] = bos
  cols = np.arange(kmax)
  ids[:, 1 : kmax + 1] = np.where(valid, words, pad)
  ids[rows, ks + 1] = sep
  start = ks + 2 + tag
  if tag:
    ids[rows, ks + 2] = fill
  if fmt == "cot":
    pos = start[:, None] + cols[None, :]
    ids[np.broadcast_to(rows[:, None], pos.shape)[valid], pos[valid]] = states[valid]
  elif fmt in ("cot_echo", "think_echo"):
    pos = start[:, None] + 2 * cols[None, :]
    r = np.broadcast_to(rows[:, None], pos.shape)[valid]
    ids[r, pos[valid]] = words[valid]
    ids[r, pos[valid] + 1] = states[valid]
  elif fmt in ("filler", "fill_states"):
    pos = start[:, None] + cols[None, :]
    ids[np.broadcast_to(rows[:, None], pos.shape)[valid], pos[valid]] = fill
  elif fmt == "copy":
    pos = start[:, None] + cols[None, :]
    ids[np.broadcast_to(rows[:, None], pos.shape)[valid], pos[valid]] = words[valid]
  if fmt in ("direct", "filler", "dense", "copy"):
    ids[rows, lens - 2] = answer
  ids[rows, lens - 1] = eos
  labels = np.full_like(ids, -100)
  # next-token labels: position j predicts token j+1, for every token after SEP
  j = np.arange(width - 1)[None, :]
  sup = (j >= (start - 1)[:, None]) & (j < (lens - 1)[:, None])
  labels[:, :-1] = np.where(sup, ids[:, 1:], -100)
  if fmt == "dense":
    labels[:, 1 : kmax + 1] = np.where(valid, states, labels[:, 1 : kmax + 1])
  elif fmt == "fill_states":
    pos = start[:, None] - 1 + cols[None, :]
    labels[np.broadcast_to(rows[:, None], pos.shape)[valid], pos[valid]] = states[valid]
  return {"input_ids": torch.from_numpy(ids), "labels": torch.from_numpy(labels), "answer": torch.from_numpy(answer)}
