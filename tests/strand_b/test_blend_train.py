import json

import pytest
import torch

from ttc_reasoning.strand_b.train import blend


def test_tiny_cell_writes_final_json(tmp_path):
  cfg = blend.BlendConfig(
    stage=0, groups=["Z60", "A5"], fmt="direct", tagged=True, demos=0, k_cap=4,
    token_budget=40_000, batch_tokens=512, check_every_tokens=20_000, log_every_tokens=20_000,
    eval_n=8, eval_ks=[1, 2, 4], amp="none", ckpt_every_s=0, compile="none",
    n_layers=2, d_model=64, n_heads=2, head_dim=32, save_model=False,
  )
  final = blend.train(cfg, device=torch.device("cpu"), out_dir=tmp_path / "cell")
  assert (tmp_path / "cell" / "final.json").exists()
  assert (tmp_path / "cell" / "config.json").exists()
  assert "k_star" in final and "groups" in final
  assert set(final["groups"]) == {"Z60", "A5"}
  assert final["stop_reason"] in ("tokens", "complete")
  assert final["tokens"] >= 40_000
  assert sum(final["group_tokens"].values()) == final["tokens"] > final["tokens_real"]


def _tiny(**kw):
  return blend.BlendConfig(**{**dict(
    stage=0, groups=["Z60", "A5"], k_cap=4, token_budget=20_000, batch_tokens=512, check_every_tokens=5_000,
    log_every_tokens=1, eval_n=8, eval_ks=[1, 2, 4], ckpt_every_s=0, compile="none",
    n_layers=2, d_model=64, n_heads=2, head_dim=32, save_model=False), **kw})


def test_interrupted_cell_resumes_to_the_same_result(tmp_path, monkeypatch):
  cpu = torch.device("cpu")
  full = blend.train(_tiny(), device=cpu, out_dir=tmp_path / "full")
  real, calls = blend.sample_train_batches, []

  def interrupt(*a, **kw):
    calls.append(1)
    if len(calls) == 10:
      blend.STOP = True
    return real(*a, **kw)

  monkeypatch.setattr(blend, "sample_train_batches", interrupt)
  with pytest.raises(SystemExit):
    blend.train(_tiny(), device=cpu, out_dir=tmp_path / "cut")
  assert (tmp_path / "cut" / "ckpt.pt").exists() and not (tmp_path / "cut" / "final.json").exists()
  resumed = blend.train(_tiny(), device=cpu, out_dir=tmp_path / "cut")
  assert (resumed["tokens"], resumed["steps_run"]) == (full["tokens"], full["steps_run"])
  logs = [[json.loads(x) for x in (tmp_path / d / "metrics.jsonl").read_text().splitlines()] for d in ("full", "cut")]
  assert [r["loss"] for r in logs[0] if "loss" in r] == pytest.approx([r["loss"] for r in logs[1] if "loss" in r])


def test_curriculum_completes_only_after_passing_at_the_cap():
  c = blend.Curriculum(["A5"], 4, 3, 0.95, 1.5, 0, 0)
  c.check({"A5": 1.0}, 1)
  assert c.k["A5"] == 4 and not c.all_complete()
  c.check({"A5": 0.5}, 2)
  assert not c.all_complete()
  c.check({"A5": 1.0}, 3)
  assert c.all_complete()


def test_stage2_arms_share_a_prompt_and_z30_routes_like_z60():
  routed, cot = blend.BlendConfig(arm="icl_routed").task(), blend.BlendConfig(arm="cot_all").task()
  assert (routed.tagged, routed.demos) == (cot.tagged, cot.demos) == (False, 2)
  assert routed.route_for("Z30") == routed.route_for("Z60") == "no_think"
  assert routed.route_for("D30") == routed.route_for("S5") == "think"


def test_crosstrain_continuation_starts_at_the_parents_k(tmp_path, monkeypatch):
  monkeypatch.setattr(blend, "RUNS_DIR", tmp_path)
  cpu = torch.device("cpu")
  kw = dict(groups=["A5"], eval_groups=["A5"], init_from="parent/model.pt", k_from_parent=True, token_budget=2_000)
  with pytest.raises(blend.MissingParent):
    blend.train(_tiny(**kw), device=cpu, out_dir=tmp_path / "child")
  parent = blend.train(_tiny(save_model=True, token_budget=2_000), device=cpu, out_dir=tmp_path / "parent")
  parent["k_cur_final"]["A5"] = 3
  (tmp_path / "parent" / "final.json").write_text(json.dumps(parent))
  child = blend.train(_tiny(**kw), device=cpu, out_dir=tmp_path / "child")
  first = json.loads((tmp_path / "child" / "metrics.jsonl").read_text().splitlines()[0])
  assert first["k_cur"] == {"A5": 3} and first["step"] == 1 and child["k_cur_final"]["A5"] >= 3


def test_crosstrain_arms_match_in_tokens_and_find_their_parents():
  for arm, parent in blend.XFER_INIT.items():
    p, c = blend.BlendConfig(stage=1, arm=parent, seed=2), blend.BlendConfig(stage=2, arm=arm, seed=2)
    assert c.init_from == f"strand_b/blend/{p.name()}/model.pt"
    assert p.token_budget == c.token_budget == 20_000 * 16_384
    assert c.groups == ["A5"] and c.eval_groups[0] == "A5" and set(c.eval_groups) == set(p.groups)
