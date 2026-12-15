import json

import numpy as np
import pytest
import torch

from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, encode, sample_batch, sample_batch_fast
from ttc_reasoning.strand_b.train import both
from ttc_reasoning.strand_b.train.trainer import TrainConfig, seq_len, train

G = get_group("A5")
V = Vocab(G.order)


@pytest.mark.parametrize("sampler", [sample_batch, sample_batch_fast])
def test_fill_states_has_the_labels_of_cot_and_no_state_in_its_inputs(sampler):
  a = sampler(G, "cot", 16, 1, 9, np.random.default_rng(3))
  b = sampler(G, "fill_states", 16, 1, 9, np.random.default_rng(3))
  assert torch.equal(a["labels"], b["labels"])
  for ids in b["input_ids"]:
    sep = (ids == V.special("SEP")).nonzero()[0].item()
    assert (ids[sep + 1 :] >= G.order).all()  # specials only


@pytest.mark.parametrize("fmt", ["fill_states", "copy", "think_echo"])
def test_seq_len_and_oracle_accuracy(fmt):
  """A model that outputs the right next token at every position scores 1, and reads only legal inputs."""
  assert len(encode(np.arange(7), G, fmt, V)[0]) == seq_len(fmt, 7)

  class Oracle(torch.nn.Module):
    def forward(self, ids):
      out = torch.zeros(*ids.shape, V.size)
      for r, row in enumerate(ids.tolist()):
        sep = row.index(V.special("SEP"))
        word = np.array(row[1:sep])
        full, _ = encode(word, G, fmt, V)
        assert row == full[: len(row)]
        target = full[len(row)] if fmt != "fill_states" else int(G.prefix_products(word)[len(row) - sep - 1])
        out[r, -1, target] = 1
      return out

  assert accuracy_at_k(Oracle(), G, fmt, 5, 16, np.random.default_rng(0), "cpu") == 1.0


KW = dict(group="A5", n_layers=2, d_model=64, n_heads=1, k_train_max=4, steps=20, eval_every=10, eval_n=8,
          eval_ks=[1, 2, 4], tokens_per_batch=512, compile="none", ckpt_every_s=0)


@pytest.mark.parametrize("fmt", ["fill_states", "copy"])
def test_format_trains(tmp_path, fmt):
  assert train(TrainConfig(fmt=fmt, **KW), device="cpu", out_dir=tmp_path)["steps_run"] == 20


def test_both_trains_and_scores_two_modes(tmp_path):
  f = both.train(both.BothConfig(**KW), device="cpu", out_dir=tmp_path)
  assert set(f["modes"]) == set(both.MODES) and f["k_star"] == f["modes"]["direct"]["k_star"]
  assert json.loads((tmp_path / "final.json").read_text())["steps_run"] == 20


def test_monitor_off_changes_no_weights_and_infer_scores_both_modes(tmp_path):
  from ttc_reasoning.strand_b.eval.format_infer import score

  for name, fn, cls in (("both", both.train, both.BothConfig), ("direct", train, TrainConfig)):
    kw = {**KW, **({} if name == "both" else {"fmt": name})}
    sds = []
    for mon in (True, False):
      d = tmp_path / f"{name}{mon}"
      fn(cls(**kw, monitor=mon), device="cpu", out_dir=d)
      sds.append(torch.load(d / "model.pt", weights_only=False)["state_dict"])
    assert all(torch.equal(sds[0][k], sds[1][k]) for k in sds[0])
    got = score(d, [1, 2], 8, torch.device("cpu"), 1)["modes"]
    assert set(got) == (set(both.MODES) if name == "both" else {name})
