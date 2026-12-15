import pytest
import torch

from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer


@pytest.mark.parametrize("pos", ["rope", "nope"])
def test_forward_and_causality(pos):
  torch.manual_seed(0)
  m = Transformer(ModelConfig(vocab_size=65, n_layers=2, d_model=64, n_heads=4, max_len=32, pos=pos)).eval()
  x = torch.randint(0, 65, (2, 16))
  logits, hidden = m(x, return_hidden=True)
  assert logits.shape == (2, 16, 65)
  assert len(hidden) == 2
  # changing a future token must not change earlier logits
  y = x.clone()
  y[:, 10] = (y[:, 10] + 1) % 65
  assert torch.allclose(m(y)[:, :10], logits[:, :10], atol=1e-5)


def test_decoupled_head_dim():
  cfg = ModelConfig(vocab_size=65, n_layers=1, d_model=64, n_heads=8, head_dim=64, max_len=32, pos="rope")
  m = Transformer(cfg).eval()
  assert m.blocks[0].qkv.weight.shape == (3 * 8 * 64, 64)
  assert m.blocks[0].proj.weight.shape == (64, 8 * 64)
  assert m(torch.randint(0, 65, (2, 16))).shape == (2, 16, 65)


def test_looped_shares_weights_and_depth_is_adjustable():
  torch.manual_seed(0)
  cfg = ModelConfig(vocab_size=65, n_layers=6, d_model=64, n_heads=1, max_len=32, n_unique=2, inject=True)
  m = Transformer(cfg).eval()
  untied = Transformer(ModelConfig(vocab_size=65, n_layers=6, d_model=64, n_heads=1, max_len=32))
  assert len(m.blocks) == 2 and m.num_params() < untied.num_params()
  x = torch.randint(0, 65, (2, 16))
  y6 = m(x)
  m.depth = 12
  assert not torch.allclose(m(x), y6)
  m.depth = 6
  assert torch.allclose(m(x), y6)


@pytest.mark.parametrize("pos", ["rope", "nope"])
@pytest.mark.parametrize("n_unique,inject", [(0, False), (2, True)])
def test_greedy_extend_matches_uncached(pos, n_unique, inject):
  torch.manual_seed(0)
  cfg = ModelConfig(
    vocab_size=65, n_layers=4, d_model=64, n_heads=2, max_len=64, pos=pos, n_unique=n_unique, inject=inject
  )
  m = Transformer(cfg).eval()
  ids = torch.randint(0, 60, (3, 12))
  ref = ids
  for _ in range(20):
    ref = torch.cat([ref, m(ref)[:, -1, :60].argmax(-1, keepdim=True)], dim=1)
  assert torch.equal(m.greedy_extend(ids, 20, 60), ref)


def test_greedy_extend_with_stitched_schedule():
  torch.manual_seed(0)
  m = Transformer(ModelConfig(vocab_size=65, n_layers=3, d_model=64, n_heads=2, max_len=64)).eval()
  m.blocks = torch.nn.ModuleList([m.blocks[i] for i in (0, 1, 1, 2)])
  m.depth = 4
  ids = torch.randint(0, 60, (2, 10))
  ref = ids
  for _ in range(15):
    ref = torch.cat([ref, m(ref)[:, -1, :60].argmax(-1, keepdim=True)], dim=1)
  assert torch.equal(m.greedy_extend(ids, 15, 60), ref)


def test_loop_variants_default_off_and_zero_init():
  """loop_emb starts at zero (same function as without it); res_scale 1.0 adds no parameters or changes."""
  base = dict(vocab_size=65, n_layers=8, d_model=64, n_heads=2, max_len=32, n_unique=1, inject=True)
  x = torch.randint(0, 65, (2, 16))
  torch.manual_seed(0)
  plain = Transformer(ModelConfig(**base)).eval()
  torch.manual_seed(0)
  le = Transformer(ModelConfig(**base, loop_emb=True)).eval()
  assert set(le.state_dict()) - set(plain.state_dict()) == {"loop_embed"}
  assert torch.allclose(le(x), plain(x))
  with torch.no_grad():
    le.loop_embed[3].fill_(1.0)  # the 4th loop's row now matters
  assert not torch.allclose(le(x), plain(x))
  le.depth = 8 * 200  # more loops than table rows: reuses the last row instead of failing
  assert le(x).shape == (2, 16, 65)
  torch.manual_seed(0)
  rs = Transformer(ModelConfig(**base, res_scale=0.25)).eval()
  assert set(rs.state_dict()) == set(plain.state_dict())
  assert not torch.allclose(rs(x), plain(x))


@pytest.mark.parametrize("loop_emb,res_scale", [(True, 1.0), (False, 0.25), (True, 0.25)])
def test_greedy_extend_matches_uncached_loop_variants(loop_emb, res_scale):
  torch.manual_seed(0)
  m = Transformer(ModelConfig(vocab_size=65, n_layers=6, d_model=64, n_heads=2, max_len=64, n_unique=2, inject=True,
                              loop_emb=loop_emb, res_scale=res_scale)).eval()
  if loop_emb:
    torch.nn.init.normal_(m.loop_embed, std=0.5)
  ids = torch.randint(0, 60, (3, 12))
  ref = ids
  for _ in range(10):
    ref = torch.cat([ref, m(ref)[:, -1, :60].argmax(-1, keepdim=True)], dim=1)
  assert torch.equal(m.greedy_extend(ids, 10, 60), ref)


def test_loop_variant_names():
  from ttc_reasoning.strand_b.train.trainer import TrainConfig

  c = TrainConfig(group="A5", fmt="direct", n_layers=16, d_model=128, n_heads=2, n_unique=1, k_train_max=128)
  assert c.name() == "A5_direct_L16_u1_d128_rope_k128_s0"  # unchanged for the earlier runs
  c2 = TrainConfig(**{**c.__dict__, "loop_emb": True, "loop_res_scale": 0.25})
  assert c2.name() == "A5_direct_L16_u1_le_rs0.25_d128_rope_k128_s0"
