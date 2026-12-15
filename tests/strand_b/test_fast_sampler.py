import numpy as np
import pytest
import torch

from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, encode, sample_batch_fast


@pytest.mark.parametrize("group", ["A5", "Z60", "S4", "PSL27"])
@pytest.mark.parametrize("fmt", ["direct", "cot", "cot_echo", "filler", "dense", "fill_states", "copy", "think_echo"])
def test_fast_batch_matches_encode(group, fmt):
  g = get_group(group)
  vocab = Vocab(g.order)
  b = sample_batch_fast(g, fmt, 32, 1, 12, np.random.default_rng(0))
  for ids, labels, ans in zip(b["input_ids"], b["labels"], b["answer"]):
    sep = (ids == vocab.special("SEP")).nonzero()[0].item()
    word = ids[1:sep].numpy()
    ref, start = encode(word, g, fmt, vocab)
    assert ids[: len(ref)].tolist() == ref
    assert (ids[len(ref) :] == vocab.pad).all()
    exp = torch.full_like(labels, -100)
    exp[start - 1 : len(ref) - 1] = torch.tensor(ref[start:])
    if fmt == "dense":
      exp[1:sep] = torch.from_numpy(g.prefix_products(word))
    if fmt == "fill_states":
      exp[start - 1 : start - 1 + len(word)] = torch.from_numpy(g.prefix_products(word))
    assert torch.equal(labels, exp)
    assert ans.item() == g.prefix_products(word)[-1]
