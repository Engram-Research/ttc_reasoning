import torch

from ttc_reasoning.strand_b.eval import blend_eval
from ttc_reasoning.strand_b.eval.kstar import k_star
from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer
from ttc_reasoning.strand_b.tasks.blend import BlendTask


def test_k_star_is_the_integer_envelope():
  assert k_star({1: 1.0, 2: 0.5, 4: 1.0}) == 1
  assert k_star({1: 1.0, 2: 0.95, 4: 0.91}) == 4


def test_evaluate_reports_every_group_and_metric():
  torch.manual_seed(0)
  model = Transformer(ModelConfig(vocab_size=192, n_layers=2, d_model=64, n_heads=2))
  task = BlendTask(groups=["Z60", "A5"], fmt="routed", tagged=False, demos=2, k_cap=8,
                   route={"Z60": "no_think", "default": "think"})
  out = blend_eval.evaluate(model, task, ["Z60", "A5"], [1, 2, 4], n=8, device=torch.device("cpu"),
                            seed=1)
  assert set(out["groups"]) == {"Z60", "A5"}
  for g in out["groups"]:
    v = out["groups"][g]
    assert {"curve", "k_star", "k_star_tf", "k90", "censored", "k_first_fail"} <= set(v)
    row = v["curve"][-1]
    assert {"acc", "acc_tf", "route_acc", "valid_route_frac", "acc_oracle_route"} <= set(row)
