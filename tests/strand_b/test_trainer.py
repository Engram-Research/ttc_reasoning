import json

from ttc_reasoning.strand_b.train.trainer import TrainConfig, train


def test_trainer_smoke(tmp_path):
  cfg = TrainConfig(
    group="Z60",
    fmt="cot",
    n_layers=1,
    d_model=32,
    n_heads=2,
    k_train_max=4,
    steps=6,
    tokens_per_batch=256,
    eval_every=3,
    eval_n=16,
    eval_ks=[1, 2, 4],
  )
  final = train(cfg, device="cpu", out_dir=tmp_path)
  assert set(final["acc"]) == {1, 2, 4}
  assert final["stop_reason"] in {"budget", "plateau", "complete"}
  assert json.loads((tmp_path / "config.json").read_text())["params"] > 0
  assert (tmp_path / "model.pt").exists()


def test_d_ff_mult_name_and_size():
  from ttc_reasoning.strand_b.tasks.word_problem import Vocab
  from ttc_reasoning.strand_b.train.trainer import build_model

  base = TrainConfig(group="A5", n_layers=2, d_model=64, n_heads=1)
  wide = TrainConfig(group="A5", n_layers=2, d_model=64, n_heads=1, d_ff_mult=16)
  assert "_ff" not in base.name() and "_ff16" in wide.name()
  n = lambda cfg: sum(p.numel() for p in build_model(cfg, Vocab(60))[0].parameters())
  assert n(wide) - n(base) == 2 * 2 * 64 * 64 * 12  # 2 layers x (in + out MLP weights), no biases


def test_dint_linear_schedule():
  from ttc_reasoning.strand_b.train.dint import DIntConfig, next_removed

  assert [next_removed(DIntConfig(), r) for r in (1, 2, 3, 8)] == [2, 3, 5, 12]
  lin = DIntConfig(removal_step=1)
  assert [next_removed(lin, r) for r in (1, 2, 3, 8)] == [2, 3, 4, 9]
  assert "_lin1" in lin.name() and "_lin" not in DIntConfig().name()
