"""Finite groups for the word-problem tasks.

T1 uses A5 (non-solvable, word problem NC1-complete). T2 uses Z60 (abelian, TC0) with the same
number of elements, so the answer space and token format match exactly. Z63 is the backup abelian
control if the mod-2 component of Z60 proves hard to learn.

Group ladder (strand_b_proposal.md section 4.1): S4 (order 24) is solvable and non-abelian, word problem in
ACC0 with constant-depth shortcuts; it separates "non-abelian" from "non-solvable". PSL(2,7) (order 168)
is simple and non-solvable like A5 (NC1-complete) with a 2.8x larger state, built here as GL(3,2), the
invertible 3x3 matrices over F2 (GL(3,2) is isomorphic to PSL(2,7)).
"""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import permutations

import numpy as np


@dataclass(frozen=True)
class Group:
  name: str
  table: np.ndarray  # table[a, b] = a * b, element ids in [0, order)
  identity: int

  @property
  def order(self) -> int:
    return self.table.shape[0]

  @cached_property
  def is_abelian(self) -> bool:
    return bool((self.table == self.table.T).all())

  def mul(self, a: int, b: int) -> int:
    return int(self.table[a, b])

  def prefix_products(self, word: np.ndarray) -> np.ndarray:
    """Running products s_i = x_1 * ... * x_i (left to right). The last entry is the answer."""
    out = np.empty(len(word), dtype=np.int64)
    s = self.identity
    for i, x in enumerate(word):
      s = self.table[s, x]
      out[i] = s
    return out


def _is_even(p: tuple[int, ...]) -> bool:
  inversions = sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j])
  return inversions % 2 == 0


def alternating_group_5() -> Group:
  elems = sorted(p for p in permutations(range(5)) if _is_even(p))
  index = {p: i for i, p in enumerate(elems)}
  n = len(elems)
  table = np.empty((n, n), dtype=np.int64)
  for i, a in enumerate(elems):
    for j, b in enumerate(elems):
      # a * b = apply a, then b
      table[i, j] = index[tuple(b[a[k]] for k in range(5))]
  return Group("A5", table, index[tuple(range(5))])


def symmetric_group_4() -> Group:
  elems = sorted(permutations(range(4)))
  index = {p: i for i, p in enumerate(elems)}
  n = len(elems)
  table = np.empty((n, n), dtype=np.int64)
  for i, a in enumerate(elems):
    for j, b in enumerate(elems):
      table[i, j] = index[tuple(b[a[k]] for k in range(4))]  # apply a, then b (as in A5)
  return Group("S4", table, index[tuple(range(4))])


def symmetric_group_5() -> Group:
  """S5 (order 120): non-solvable like A5 (NC1-complete) with twice the elements. With A5 and PSL(2,7) it
  gives three groups of one complexity class at orders 60, 120 and 168 (the operator-size axis)."""
  elems = sorted(permutations(range(5)))
  index = {p: i for i, p in enumerate(elems)}
  n = len(elems)
  table = np.empty((n, n), dtype=np.int64)
  for i, a in enumerate(elems):
    for j, b in enumerate(elems):
      table[i, j] = index[tuple(b[a[k]] for k in range(5))]  # apply a, then b (as in A5)
  return Group("S5", table, index[tuple(range(5))])


def psl_2_7() -> Group:
  bits = np.array([[(m >> (3 * r + c)) & 1 for r in range(3) for c in range(3)] for m in range(512)])
  mats = bits.reshape(512, 3, 3)
  det = np.round(np.linalg.det(mats)).astype(np.int64) % 2
  elems = mats[det == 1]  # 168 invertible matrices over F2
  key = {m.tobytes(): i for i, m in enumerate(elems)}
  n = len(elems)
  prod = np.einsum("aij,bjk->abik", elems, elems) % 2
  table = np.array([[key[prod[i, j].tobytes()] for j in range(n)] for i in range(n)], dtype=np.int64)
  return Group("PSL27", table, key[np.eye(3, dtype=elems.dtype).tobytes()])


def cyclic_group(n: int) -> Group:
  idx = np.arange(n)
  return Group(f"Z{n}", (idx[:, None] + idx[None, :]) % n, 0)


def dihedral_group(m: int = 15) -> Group:
  """D_{2m}: symmetries of an m-gon, order 2m. Element = (r^i, s^j); (i,j)*(k,l) = (i + (-1)^j k, j+l)."""
  elems = [(i, j) for i in range(m) for j in range(2)]
  index = {e: i for i, e in enumerate(elems)}
  n = len(elems)
  table = np.empty((n, n), dtype=np.int64)
  for i, (a, p) in enumerate(elems):
    for j, (b, q) in enumerate(elems):
      table[i, j] = index[(a + (b if p == 0 else -b)) % m, (p + q) % 2]
  return Group(f"D{2 * m}", table, index[(0, 0)])


GROUPS = {
  "A5": alternating_group_5,
  "Z60": lambda: cyclic_group(60),
  "Z63": lambda: cyclic_group(63),
  "S4": symmetric_group_4,
  "S5": symmetric_group_5,
  "PSL27": psl_2_7,
  "Z30": lambda: cyclic_group(30),
  "D30": lambda: dihedral_group(15),
}


@lru_cache(maxsize=None)
def get_group(name: str) -> Group:
  """Cached: every caller shares one immutable table (tables are never mutated)."""
  return GROUPS[name]()
