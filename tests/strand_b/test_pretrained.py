"""PretrainedLM on a tiny random Llama (no download beyond a small tokenizer; skipped offline)."""

import pytest
import torch

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
  from ttc_reasoning.strand_b.models.pretrained import PretrainedLM

  try:
    tok = transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")
  except Exception:
    pytest.skip("tokenizer not available offline")
  d = tmp_path_factory.mktemp("tiny_llama")
  cfg = transformers.LlamaConfig(
    vocab_size=len(tok),
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    tie_word_embeddings=True,
  )
  transformers.LlamaForCausalLM(cfg).save_pretrained(d)
  tok.save_pretrained(d)
  return PretrainedLM(str(d), vocab_size=64)


def test_logits_restricted_to_task_tokens(tiny):
  ids = torch.randint(0, 64, (2, 9))
  out = tiny(ids)
  assert out.shape == (2, 9, 64)
  assert len(set(tiny.tok_map.tolist())) == 64
  full = tiny.lm(input_ids=tiny.tok_map[ids]).logits[..., tiny.tok_map]
  assert torch.allclose(out, full, atol=1e-5)


def test_kv_cache_greedy_matches_uncached(tiny):
  ids = torch.randint(0, 64, (3, 6))
  a = tiny.greedy_extend(ids, 8, 60)
  tiny.stitched = True
  b = tiny.greedy_extend(ids, 8, 60)
  tiny.stitched = False
  assert torch.equal(a, b)


def test_layer_schedule_and_save_roundtrip(tiny, tmp_path):
  from ttc_reasoning.strand_b.models.pretrained import load_model
  from ttc_reasoning.strand_b.train.trainer import save_model

  ids = torch.randint(0, 64, (2, 7))
  base = tiny(ids)
  tiny.set_layer_schedule([0, 1, 2, 1, 2, 3])
  assert len(tiny.body.layers) == 6 and not torch.allclose(tiny(ids), base)
  tiny.set_layer_schedule(list(range(4)))
  assert torch.allclose(tiny(ids), base)
  save_model(tiny, None, tmp_path / "model.pt")
  assert torch.allclose(load_model(tmp_path / "model.pt", "cpu")(ids), base, atol=1e-6)


def test_non_admitted_model_type_refused(tmp_path):
  from ttc_reasoning.strand_b.models.pretrained import PretrainedLM

  transformers.GPT2Config(n_layer=1, n_embd=32, n_head=2).save_pretrained(tmp_path)
  with pytest.raises(ValueError, match="not admitted"):
    PretrainedLM(str(tmp_path), vocab_size=8)


@pytest.mark.parametrize("tied", [True, False])
def test_partial_reinit(tmp_path, tied):
  """rand_embed replaces exactly the embedding matrices, rand_blocks exactly everything else."""
  from ttc_reasoning.strand_b.models.pretrained import PretrainedLM, embedding_params

  try:
    tok = transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")
  except Exception:
    pytest.skip("tokenizer not available offline")
  cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
  torch.manual_seed(0)
  transformers.LlamaForCausalLM(cfg).save_pretrained(tmp_path)
  tok.save_pretrained(tmp_path)
  ref = dict(PretrainedLM(str(tmp_path), 16).lm.named_parameters())
  for init in ("rand_embed", "rand_blocks"):
    torch.manual_seed(1)
    m = PretrainedLM(str(tmp_path), 16, init=init)
    emb = embedding_params(m.lm)
    assert len(emb) == (1 if tied else 2)
    for n, p in m.lm.named_parameters():
      same = torch.equal(p, ref[n])
      if n in emb:
        assert same == (init == "rand_blocks"), (init, n)
      elif "norm" not in n:  # norms initialise to ones, so a fresh copy can equal the saved one
        assert same == (init == "rand_embed"), (init, n)
  with pytest.raises(ValueError, match="unknown init"):
    PretrainedLM(str(tmp_path), 16, init="bogus")
