import numpy as np
import pytest

from ttc_reasoning.strand_b.tasks.groups import get_group


@pytest.mark.parametrize("name,order,abelian", [("A5", 60, False), ("Z60", 60, True), ("Z63", 63, True)])
def test_group_axioms(name, order, abelian):
  g = get_group(name)
  t = g.table
  assert g.order == order
  assert g.is_abelian == abelian
  # identity
  assert (t[g.identity] == np.arange(order)).all()
  assert (t[:, g.identity] == np.arange(order)).all()
  # Latin square <=> closure + cancellation, which gives inverses for a finite monoid
  for row in t:
    assert sorted(row.tolist()) == list(range(order))
  # associativity
  a, b, c = np.meshgrid(np.arange(order), np.arange(order), np.arange(order), indexing="ij")
  assert (t[t[a, b], c] == t[a, t[b, c]]).all()


def test_a5_is_not_solvable_cheaply():
  # A5 is perfect: its commutator subgroup is itself
  g = get_group("A5")
  t = g.table
  inv = np.argmax(t == g.identity, axis=1)
  comms = {int(t[t[a, b], t[inv[a], inv[b]]]) for a in range(60) for b in range(60)}
  closure = set(comms)
  while True:
    new = {int(t[x, y]) for x in closure for y in closure} | closure
    if new == closure:
      break
    closure = new
  assert len(closure) == 60


def test_prefix_products_end_in_answer():
  g = get_group("A5")
  rng = np.random.default_rng(0)
  word = rng.integers(0, 60, size=17)
  s = g.identity
  for x in word:
    s = g.mul(s, int(x))
  assert g.prefix_products(word)[-1] == s
