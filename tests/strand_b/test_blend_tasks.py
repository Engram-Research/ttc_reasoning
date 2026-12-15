import numpy as np
import pytest
import torch

from ttc_reasoning.strand_b.tasks.blend import (
  BOS, EOS, NO_THINK, SEP, THINK, BlendTask, bayes_ceiling, bayes_word_acc, build_batch,
  eval_grid, sample_eval_batch, sample_train_batches,
)
from ttc_reasoning.strand_b.tasks.groups import get_group


def _task(fmt="direct", groups=("Z60", "A5"), tagged=False, demos=0, route=None):
  return BlendTask(groups=list(groups), fmt=fmt, tagged=tagged, demos=demos, k_cap=16,
                   route=route or {"Z60": "no_think", "default": "think"})


def test_identity_is_preserved_for_psl27():
  assert get_group("PSL27").identity == 76
  b = build_batch(_task(groups=("PSL27",)), torch.tensor([1]), ["PSL27"], device="cpu",
                  rng=torch.Generator().manual_seed(0))
  x = int(b.x[0, 0])
  assert int(b.answer_token[0]) == x  # one element: identity * x == x
  assert 0 <= x < 168


def test_every_target_label_is_one_position_earlier():
  for fmt in ("direct", "cot", "cot_echo", "routed"):
    for groups in (("Z60", "A5"), ("Z60", "S4", "A5", "PSL27")):
      t = _task(fmt, groups)
      rng = torch.Generator().manual_seed(3)
      mixed = build_batch(t, torch.tensor([1, 3, 4, 2]), [groups[i % len(groups)] for i in range(4)], device="cpu", rng=rng)
      subs = sample_train_batches(t, {g: 4 for g in groups}, rng=rng, token_budget=300)
      for b in [mixed] + [s[2] for s in subs]:
        for r in range(b.ids.shape[0]):
          for p in range(int(b.pre[r]), int(b.lengths[r])):
            assert int(b.labels[r, p - 1]) == int(b.ids[r, p]), (fmt, p)
          assert int(b.labels[r, b.answer_pos[r]]) == int(b.answer_token[r])


def test_weights_are_token_shares_with_little_padding():
  t = BlendTask(fmt="direct", group_weights={"Z60": .2, "S4": .2, "A5": .25, "PSL27": .35})
  subs = sample_train_batches(t, {"Z60": 128, "S4": 48, "A5": 32, "PSL27": 4}, rng=torch.Generator().manual_seed(0))
  for g, w, b in subs:
    assert b.ids.numel() == pytest.approx(w * 16384, rel=0.06), g
  z = BlendTask(groups=["Z60"], fmt="routed", tagged=False, demos=2, route={"Z60": "no_think", "default": "think"})
  (_, _, b), = sample_train_batches(z, {"Z60": 64}, rng=torch.Generator().manual_seed(0))
  assert b.ids.shape[1] == 1 + 10 + 64 + 1 + 3  # NO_THINK rows are not padded to the THINK length


def test_layout_markers():
  t = _task("direct", tagged=True)
  b = build_batch(t, torch.tensor([2]), ["Z60"], device="cpu", rng=torch.Generator().manual_seed(0))
  row = b.ids[0]
  assert int(row[0]) == BOS
  assert int(row[int(b.pre[0]) - 1]) == SEP
  assert int(row[int(b.lengths[0]) - 1]) == EOS


def test_routed_route_tokens():
  t = _task("routed", groups=("Z60", "A5"), demos=2)
  b = build_batch(t, torch.tensor([4, 2, 3, 1]), ["Z60", "A5", "A5", "Z60"], device="cpu",
                  rng=torch.Generator().manual_seed(4))
  for r, g in enumerate(b.groups):
    want = NO_THINK if g == "Z60" else THINK
    assert int(b.ids[r, int(b.pre[r])]) == want
    assert int(b.route_token[r]) == want
    assert int(b.ids[r, int(b.route_pos[r]) + 1]) == want


def test_eval_is_deterministic_and_shared():
  t = _task("cot_echo", tagged=True)
  a = sample_eval_batch(t, "A5", 8, 16, device="cpu", seed=11)
  b = sample_eval_batch(t, "A5", 8, 16, device="cpu", seed=11)
  c = sample_eval_batch(t, "A5", 8, 16, device="cpu", seed=12)
  assert torch.equal(a.ids, b.ids)
  assert not torch.equal(a.x, c.x)


def test_eval_grid_ends_at_cap():
  for cap in (4, 8, 128, 192):
    g = eval_grid(cap)
    assert g[-1] == cap and g == sorted(set(g))


def _brute_force(word, true, groups, priors):
  """Independent reference: posterior over groups with plain Python loops."""
  mass = {}
  for g in groups:
    grp = get_group(g)
    if max(word) < grp.order:
      s = int(grp.prefix_products(np.array(word))[-1])
      mass[s] = mass.get(s, 0.0) + priors[g] * (24 / grp.order) ** len(word)
  best = [a for a, m in mass.items() if m >= max(mass.values()) * (1 - 1e-9)]
  y = int(get_group(true).prefix_products(np.array(word))[-1])
  return (y in best) / len(best)


def test_bayes_word_acc_matches_brute_force():
  gs = ["Z60", "S4", "A5", "PSL27"]
  for pri in ({g: .25 for g in gs}, {"Z60": .2, "S4": .2, "A5": .25, "PSL27": .35}):
    for true in gs:
      for k in (1, 2, 3, 8):
        x = torch.randint(0, get_group(true).order, (40, k), generator=torch.Generator().manual_seed(k))
        got = bayes_word_acc(x, true, gs, pri)
        want = [_brute_force(w, true, gs, pri) for w in x.tolist()]
        assert got.tolist() == pytest.approx(want), (true, k)


def test_ambiguous_ceiling():
  gs = ["Z60", "S4", "A5", "PSL27"]
  c = {g: bayes_ceiling(g, gs, 32, 2000, 1) for g in gs}
  assert c["S4"] > 0.99 and c["PSL27"] > 0.99  # token ids reveal these two
  assert 0.46 < c["Z60"] < 0.56 and 0.46 < c["A5"] < 0.56  # 1/2 + 1/120
  assert all(bayes_ceiling(g, gs, 1, 50, 1) == 1.0 for g in gs)  # k=1: the answer is x_1 in every group


def test_psl27_prefix_uses_identity_not_zero():
  g = get_group("PSL27")
  b = build_batch(_task(groups=("PSL27",), tagged=True), torch.tensor([3]), ["PSL27"],
                  device="cpu", rng=torch.Generator().manual_seed(0))
  # replace the drawn word with the known one: rebuild the answer from x
  xs = b.x[0, :3].tolist()
  assert int(b.answer_token[0]) == g.prefix_products(np.array(xs))[-1]
  assert int(b.answer_token[0]) != g.identity  # a random 3-word product is not the identity
