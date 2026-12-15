import numpy as np
import pytest

from ttc_reasoning.strand_b.tasks.extrap import T6_ORDERS, KHop, PermTransfer, StateMachine, _words_avoiding


def test_t6_group_orders_and_closure():
  t = PermTransfer()
  for g, n in T6_ORDERS.items():
    el = t.elems[g]
    assert len(el) == n, g
    s = {tuple(e) for e in el}
    a, b = el[3], el[-1]
    assert tuple(b[a]) in s  # closed under composition (a then b)
  # solvable training groups, non-solvable test groups: A5 fixes points 5 and 6, S4 fixes 4-6
  assert (t.elems["A5"][:, 5:] == [5, 6]).all() and (t.elems["S4"][:, 4:] == [4, 5, 6]).all()


@pytest.mark.parametrize("fmt", ["direct", "cot", "cot_echo"])
def test_t6_answer_is_the_product(fmt):
  t, k, n = PermTransfer(), 5, 32
  prompt, target = t.sample("PSL27", fmt, k, n, np.random.default_rng(0))
  words = prompt[:, 1:-1].reshape(n, k, 7)
  s = np.broadcast_to(np.arange(7), (n, 7))
  for i in range(k):
    s = np.take_along_axis(words[:, i], s, axis=1)
  assert (target[:, -8:-1] == s).all() and (target[:, -1] == t.special("EOS")).all()
  assert target.shape[1] == {"direct": 7, "cot": 7 * k, "cot_echo": 14 * k}[fmt] + 1
  assert (prompt < t.n_cls).sum() == n * 7 * k  # every element token is a point


def test_t6_control_mixes_a5_into_training():
  t = PermTransfer(control_frac=0.5)
  p, _ = t.sample("train", "direct", 1, 4000, np.random.default_rng(0))
  a5 = {tuple(e) for e in t.elems["A5"]} - {tuple(e) for g in t.train_groups for e in t.elems[g]}
  share = np.mean([tuple(r) in a5 for r in p[:, 1:8]])
  assert 0.35 < share < 0.6  # half are A5 words; some A5 elements also lie in S4 / training groups


def _run_machine(rules, q, word):
  for a in word:
    q = rules[a, q]
  return q


@pytest.mark.parametrize("split", ["n1", "n3", "n4"])
@pytest.mark.parametrize("fmt", ["direct", "cot", "cot_echo"])
def test_t4_rules_in_context(split, fmt):
  t, k, n = StateMachine(), 6, 64
  prompt, target = t.sample(split, fmt, k, n, np.random.default_rng(1))
  S, M = t.S, t.M
  for i in range(n):
    rules = np.empty((M, S), dtype=int)
    for a, s, s2 in prompt[i, 1 : 1 + 3 * M * S].reshape(-1, 3):
      rules[a - S, s] = s2
    anchor, word = prompt[i, 1 + 3 * M * S], prompt[i, 2 + 3 * M * S : -1] - S
    ans = target[i, -2]
    if split == "n4":
      assert prompt[i, -1] == t.special("QB")
      assert _run_machine(rules, ans, word) == anchor  # the start state leads to the given end state
    else:
      assert prompt[i, -1] == t.special("SEP") and _run_machine(rules, anchor, word) == ans


def test_n3_uses_heldout_pairs_and_training_avoids_them():
  t = StateMachine()
  rng = np.random.default_rng(2)
  w = _words_avoiding(rng, 500, 16, t.M, t.banned)
  assert not t.banned[w[:, :-1], w[:, 1:]].any()
  p, _ = t.sample("n3", "direct", 16, 200, rng)
  w3 = p[:, 2 + 3 * t.M * t.S : -1] - t.S
  assert (t.banned[w3[:, :-1], w3[:, 1:]].sum(1) >= 1).all()


@pytest.mark.parametrize("split", ["n1", "n4"])
def test_t3_khop(split):
  t, k, n = KHop(), 5, 64
  prompt, target = t.sample(split, "cot_echo", k, n, np.random.default_rng(3))
  for i in range(n):
    anchor, rels, ans = prompt[i, 1], prompt[i, 2:-1] - t.E, target[i, -2]
    e = ans if split == "n4" else anchor
    for r in rels:
      e = t.rel[r, e]
    assert e == (anchor if split == "n4" else ans)
  fp, ft = t.facts(32, np.random.default_rng(4))
  assert (t.rel[fp[:, 2] - t.E, fp[:, 1]] == ft[:, 0]).all()


@pytest.mark.parametrize("task", ["T3", "T4", "T6"])
def test_extrap_trainer_smoke(tmp_path, task):
  from ttc_reasoning.strand_b.train.extrap_trainer import ExtrapConfig, train

  cfg = ExtrapConfig(
    task=task,
    fmt="cot_echo",
    n_layers=1,
    d_model=32,
    n_heads=2,
    k_train_max=4,
    steps=4,
    tokens_per_batch=512,
    eval_every=2,
    eval_n=8,
    eval_ks=[1, 2, 4],
    control_frac=0.1,
  )
  final = train(cfg, device="cpu", out_dir=tmp_path)
  assert set(final["acc"]) == {"train", *cfg.make_task().splits}
  assert all(k > max(cfg.eval_ks) or k not in cfg.eval_ks for k in final["n2_ks"])
  assert (tmp_path / "model.pt").exists()
