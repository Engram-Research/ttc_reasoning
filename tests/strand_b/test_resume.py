import json

import torch

from ttc_reasoning.strand_b.train import runtime
from ttc_reasoning.strand_b.train.trainer import TrainConfig, train

CFG = dict(
  group="S4",
  fmt="direct",
  n_layers=1,
  d_model=32,
  n_heads=2,
  k_train_max=4,
  curriculum=False,
  tokens_per_batch=256,
  eval_every=5,
  eval_n=16,
  eval_ks=[1, 2, 4],
  ckpt_every_s=1e-9,
)


def test_resume_matches_uninterrupted(tmp_path, monkeypatch):
  ref = train(TrainConfig(steps=20, **CFG), device="cpu", out_dir=tmp_path / "ref")
  # interrupted run: keep the step-10 checkpoint by making the final cleanup a no-op, then resume
  monkeypatch.setattr(runtime.Checkpointer, "clear", lambda self: None)
  train(TrainConfig(steps=10, **CFG), device="cpu", out_dir=tmp_path / "cut")
  monkeypatch.undo()
  assert torch.load(tmp_path / "cut" / "ckpt.pt", weights_only=False)["step"] == 10
  (tmp_path / "cut" / "final.json").unlink()
  res = train(TrainConfig(steps=20, **CFG), device="cpu", out_dir=tmp_path / "cut")
  assert not (tmp_path / "cut" / "ckpt.pt").exists()
  steps = [json.loads(r)["step"] for r in (tmp_path / "cut" / "metrics.jsonl").read_text().splitlines()]
  assert steps == [5, 10, 15, 20]
  a = torch.load(tmp_path / "ref" / "model.pt", weights_only=False)["state_dict"]
  b = torch.load(tmp_path / "cut" / "model.pt", weights_only=False)["state_dict"]
  assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
  assert res["acc"] == ref["acc"]


def test_bf16_refused_off_cuda():
  import pytest

  with pytest.raises(ValueError):
    runtime.resolve_amp("bf16", torch.device("cpu"))


def test_lr_tag_and_amp_suffix():
  assert TrainConfig().name().endswith("_s0")  # fp32 names unchanged from the local runs
  assert TrainConfig(amp="bf16").name().endswith("_s0_bf16")
  assert TrainConfig(pretrained="Qwen/Qwen3-0.6B-Base", lr=1e-4, lr_tag=True).name().endswith("_lr0.0001")


def test_token_cap_stops_run(tmp_path):
  f = train(TrainConfig(steps=1000, max_tokens=3000, **CFG), device="cpu", out_dir=tmp_path)
  assert f["stop_reason"] == "tokens" and 3000 <= f["tokens"] < 3000 + 5 * 256 + 256
