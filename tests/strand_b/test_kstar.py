import numpy as np
import pytest
import torch

from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, cot_step_reliability, k_star
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab


class Oracle(torch.nn.Module):
  """Emits a one-hot logit on the correct next token for any format, given the sequence so far."""

  def __init__(self, group, fmt):
    super().__init__()
    self.g, self.fmt, self.v = group, fmt, Vocab(group.order)

  def forward(self, ids):
    sep = self.v.special("SEP")
    out = torch.zeros(*ids.shape, self.v.size)
    for b, row in enumerate(ids.tolist()):
      s_pos = row.index(sep)
      word = np.array(row[1:s_pos])
      states = self.g.prefix_products(word)
      k = len(word)
      for t in range(s_pos, len(row)):
        i = t - s_pos  # number of tokens already emitted after SEP
        if self.fmt == "cot":
          nxt = int(states[i]) if i < k else self.v.special("EOS")
        elif self.fmt == "cot_echo":
          nxt = (int(word[i // 2]) if i % 2 == 0 else int(states[i // 2])) if i < 2 * k else self.v.special("EOS")
        elif self.fmt == "direct":
          nxt = int(states[-1]) if i == 0 else self.v.special("EOS")
        else:
          nxt = self.v.special("FILL") if i < k else int(states[-1])
        out[b, t, nxt] = 1.0
    return out


@pytest.mark.parametrize("fmt", ["direct", "cot", "cot_echo", "filler"])
def test_oracle_scores_perfectly(fmt):
  g = get_group("A5")
  acc = accuracy_at_k(Oracle(g, fmt), g, fmt, k=7, n=20, rng=np.random.default_rng(0), device="cpu")
  assert acc == 1.0


@pytest.mark.parametrize("fmt", ["cot", "cot_echo"])
def test_oracle_step_reliability(fmt):
  g = get_group("A5")
  rng = np.random.default_rng(0)
  assert cot_step_reliability(Oracle(g, fmt), g, k=5, n=10, rng=rng, device="cpu", fmt=fmt) == 1.0


class StateOnlyWrong(Oracle):
  """Oracle that gets every echo right and every state wrong: step_p must be 0, not 0.5."""

  def forward(self, ids):
    out = super().forward(ids)
    sep = self.v.special("SEP")
    for b, row in enumerate(ids.tolist()):
      s_pos = row.index(sep)
      for t in range(s_pos + 1, len(row), 2):  # positions that predict a state token
        out[b, t] = out[b, t].roll(1)
    return out


def test_step_reliability_scores_states_only():
  g = get_group("A5")
  rng = np.random.default_rng(0)
  assert cot_step_reliability(StateOnlyWrong(g, "cot_echo"), g, k=5, n=10, rng=rng, device="cpu", fmt="cot_echo") == 0.0


def test_k_star_requires_contiguous_success():
  assert k_star({1: 1.0, 2: 0.95, 4: 0.5, 8: 0.92}) == 2
  assert k_star({1: 0.2}) == 0


def test_probe_k_range_and_holes():
  from ttc_reasoning.strand_b.eval.probe import holes, k_range

  assert k_range(1, 5, 0) == [1, 2, 3, 4, 5]
  assert k_range(1, 16, 1.5) == [1, 2, 3, 4, 6, 9, 14]
  assert holes({1: 1.0, 2: 0.5, 3: 0.95, 4: 0.1}) == (2, [2])
  assert holes({1: 1.0, 2: 0.95}) == (None, [])
