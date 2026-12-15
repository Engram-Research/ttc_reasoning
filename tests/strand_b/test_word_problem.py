import numpy as np
import pytest

from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, encode, sample_batch


@pytest.mark.parametrize("fmt", ["direct", "cot", "cot_echo", "filler"])
def test_answer_position(fmt):
  g = get_group("A5")
  vocab = Vocab(g.order)
  word = np.array([3, 41, 7, 59])
  ids, start = encode(word, g, fmt, vocab)
  answer = int(g.prefix_products(word)[-1])
  assert ids[start - 1] == vocab.special("SEP")
  assert ids[-1] == vocab.special("EOS")
  assert ids[-2] == answer
  post_sep = {"direct": 2, "cot": len(word) + 1, "cot_echo": 2 * len(word) + 1, "filler": len(word) + 2}
  assert len(ids) - start == post_sep[fmt]
  if fmt == "cot_echo":
    assert ids[start : start + 2 * len(word) : 2] == word.tolist()


def test_a5_and_z60_share_vocab():
  assert Vocab(get_group("A5").order).size == Vocab(get_group("Z60").order).size


def test_batch_labels_supervise_only_targets():
  g = get_group("Z60")
  b = sample_batch(g, "cot", batch_size=8, k_min=2, k_max=10, rng=np.random.default_rng(0))
  ids, labels = b["input_ids"], b["labels"]
  assert ids.shape == labels.shape
  for i in range(len(ids)):
    sup = (labels[i] != -100).nonzero().flatten()
    # labels are the next token
    assert (labels[i, sup] == ids[i, sup + 1]).all()
    # the answer is the label right before EOS
    assert labels[i, sup[-2]] == b["answer"][i]


@pytest.mark.parametrize("parent", ["cot", "cot_echo"])
def test_dint_removal(parent):
  from ttc_reasoning.strand_b.tasks.word_problem import encode_dint

  g = get_group("A5")
  vocab = Vocab(g.order)
  word = np.array([3, 41, 7, 59, 12])
  full, start = encode(word, g, parent, vocab)
  assert encode_dint(word, g, parent, 0, vocab) == (full, start)
  per = 1 if parent == "cot" else 2
  ids, s = encode_dint(word, g, parent, 2, vocab)
  assert s == start and ids == full[:start] + full[start + 2 * per :]
  assert ids[-2] == int(g.prefix_products(word)[-1])
  direct = encode(word, g, "direct", vocab)
  assert encode_dint(word, g, parent, len(word), vocab) == direct
  assert encode_dint(word, g, parent, len(word) + 3, vocab) == direct


def test_dense_labels_are_running_products():
  g = get_group("A5")
  vocab = Vocab(g.order)
  b = sample_batch(g, "dense", batch_size=8, k_min=2, k_max=10, rng=np.random.default_rng(0))
  direct = sample_batch(g, "direct", batch_size=8, k_min=2, k_max=10, rng=np.random.default_rng(0))
  assert (b["input_ids"] == direct["input_ids"]).all()
  for ids, labels, ans in zip(b["input_ids"], b["labels"], b["answer"]):
    sep = (ids == vocab.special("SEP")).nonzero()[0].item()
    assert labels[1:sep].tolist() == g.prefix_products(ids[1:sep].numpy()).tolist()
    assert labels[0] == -100 and labels[sep] == ans  # the answer is still read at SEP
