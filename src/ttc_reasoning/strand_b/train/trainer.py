"""B1 trainer: one (task, format, architecture, seed) cell, trained on freshly sampled data.

Data is generated online, so there is no train/test overlap to manage. Lengths are uniform over
[1, k_max_current]. With `curriculum`, k_max_current starts at `k_start` and grows by
`curriculum_growth` whenever accuracy at the current maximum reaches `curriculum_threshold`, up to
`k_train_max`.

k* must measure capacity, not training budget. So the learning rate is constant after warmup by
default (a decaying schedule starves late curriculum stages), and a run stops on one of:
  complete: accuracy at k_train_max reached the threshold
  plateau:  no curriculum advance for `stage_patience` steps, then `lr_drops` further windows of
            `lr_drop_patience` steps, each at lr x `lr_drop_factor` (the capacity estimate). The
            drops separate "cannot learn this k" from "lr too high to settle"; lr resets on advance
  budget:   `steps` exhausted while still advancing (k* is then a lower bound; rerun with more steps)
  tokens:   `max_tokens` training-token cap reached (the Tier P/M budget; k* is a lower bound)
  time:     `max_time_s` wall-clock cap reached (a cost guard for rented GPUs; k* is a lower bound)

Runtime (train/runtime.py): fp32 unless `amp: bf16`; torch.compile and the vectorised sampler default to
on under CUDA only; a resumable checkpoint every `ckpt_every_s`. With `pretrained` set, the model is a
Hugging Face decoder (models/pretrained.py, Tier P), pretrained or randomly initialised (`init`).

  python -m ttc_reasoning.strand_b.train.trainer --group A5 --fmt cot --n-layers 2 --k-train-max 64
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.common.device import get_device, seed_everything
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, cot_step_reliability, k_star
from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, sample_batch, sample_batch_fast
from ttc_reasoning.strand_b.train import runtime


@dataclass
class TrainConfig:
  group: str = "A5"
  fmt: str = "cot"
  n_layers: int = 2
  d_model: int = 256
  n_heads: int = 4
  head_dim: int = 0  # 0: d_model // n_heads
  d_ff_mult: int = 4  # MLP width as a multiple of d_model (operator-capacity cells)
  d_ff: int = 0  # > 0: explicit MLP width (overrides d_ff_mult; Proposal 4 compressed shapes)
  n_unique: int = 0  # > 0: B-loop, n_unique shared blocks applied for n_layers block applications
  inject: bool = True  # looped models only: re-add the input embedding each loop
  loop_emb: bool = False  # looped models only: learned loop-index embedding (models/transformer.py)
  loop_res_scale: float = 1.0  # residual-update scale in every block (e.g. 1/sqrt(T)); 1.0 = unchanged
  loop_sample: bool = False  # looped models only: train with loops ~ U{r/2, ..., 2r}, r = n_layers / n_unique
  eval_loop_mults: list[float] = field(default_factory=lambda: [0.5, 1, 2, 4])  # final eval at these x loops
  pos: str = "rope"
  k_train_max: int = 64
  curriculum: bool = True
  k_start: int = 2
  curriculum_threshold: float = 0.95
  curriculum_growth: float = 1.5
  stage_patience: int = 6000
  lr_drops: int = 2
  lr_drop_factor: float = 0.2
  lr_drop_patience: int = 3000
  steps: int = 30000
  tokens_per_batch: int = 32768
  lr: float = 1e-3
  lr_schedule: str = "constant"
  weight_decay: float = 0.01
  warmup: int = 200
  grad_clip: float = 1.0
  eval_every: int = 250
  eval_n: int = 512
  eval_ks: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])
  eval_k_factor: int = 2  # periodic evals cover k <= eval_k_factor * k_cur; the final eval covers all eval_ks
  monitor: bool = True  # False: skip the periodic accuracy curves (the curriculum check at k_cur and the final eval stay)
  seed: int = 0
  run_name: str = ""
  # runtime (see train/runtime.py)
  amp: str = "none"  # none | bf16 (CUDA only)
  compile: str = "auto"  # auto: on under CUDA
  fast_data: str = "auto"  # auto: vectorised sampler under CUDA (different random stream from the loop sampler)
  micro_batch_tokens: int = 0  # > 0: gradient accumulation over chunks of about this many tokens
  ckpt_every_s: float = 900.0  # resumable checkpoint interval; 0 disables
  ckpt_overwrite: bool = False  # delete the old checkpoint before writing (when two do not fit on the volume)
  max_time_s: float = 0.0  # > 0: stop with reason "time" after this much training wall-clock
  max_tokens: float = 0.0  # > 0: stop with reason "tokens" after this many training tokens (hardware-independent cap)
  # Tier P (models/pretrained.py)
  pretrained: str = ""  # Hugging Face model id; empty: Tier X/M Transformer
  init: str = "pretrained"  # pretrained | random (same configuration, random weights)
  revision: str = ""  # Hugging Face revision of `pretrained` (Pythia checkpoints: "step0" .. "step143000")
  grad_ckpt: bool = False
  qwen_shape: dict = field(default_factory=dict)  # shape overrides of `pretrained` (random init): graft donors
  lr_from: str = ""  # experiment of an lr pilot: use the lr of the best pilot cell for the same model
  save_model: bool = True  # False: write final.json only (lr pilots)
  save_dtype: str = "fp32"  # fp32 | bf16 (halves Tier P artefacts; keep fp32 for D-int parents)
  lr_tag: bool = False  # append the lr to the cell name (lr pilots, where cells differ only in lr)
  # Proposal 4 trajectories: weights (fp32) at these optimiser steps -> snapshots/step{N:06d}.pt; not in the name
  snapshot_steps: list = field(default_factory=list)
  init_from: str = (
    ""  # model.pt under RUNS_DIR to start from (continuations: weights only, fresh optimiser and schedule)
  )

  def name(self) -> str:
    amp = "_bf16" if self.amp == "bf16" else ""  # fp32 names are unchanged from the local runs
    amp += f"_lr{self.lr:g}" if self.lr_tag else ""
    if self.pretrained:
      short = self.pretrained.split("/")[-1] + (f"@{self.revision}" if self.revision else "")
      if self.qwen_shape:
        sh = self.qwen_shape
        short += f"_L{sh.get('num_hidden_layers', '')}d{sh.get('hidden_size', '')}f{sh.get('intermediate_size', '')}"
      return self.run_name or f"{self.group}_{self.fmt}_{short}_{self.init}_k{self.k_train_max}_s{self.seed}{amp}"
    hd = self.head_dim or self.d_model // self.n_heads
    # the attention shape is tagged only when it departs from the default of 64-wide heads summing to d_model
    att = "" if (hd == 64 and self.n_heads * hd == self.d_model) else f"_h{self.n_heads}x{hd}"
    att += f"_ff{self.d_ff_mult}" if self.d_ff_mult != 4 else ""
    att += f"_ffw{self.d_ff}" if self.d_ff else ""
    loop = f"_u{self.n_unique}{'rr' if self.loop_sample else ''}" if self.n_unique else ""
    loop += "_le" if self.loop_emb else ""
    loop += f"_rs{self.loop_res_scale:g}" if self.loop_res_scale != 1.0 else ""
    return self.run_name or (
      f"{self.group}_{self.fmt}_L{self.n_layers}{loop}_d{self.d_model}{att}_{self.pos}_k{self.k_train_max}_s{self.seed}{amp}"
    )


def seq_len(fmt: str, k: int) -> int:
  return {
    "direct": k + 4, "dense": k + 4, "cot": 2 * k + 3, "cot_echo": 3 * k + 3, "filler": 2 * k + 4,
    "fill_states": 2 * k + 3, "copy": 2 * k + 4, "think_echo": 3 * k + 4, "both": 3 * k + 4,
  }[fmt]


def lr_at(step: int, cfg: TrainConfig) -> float:
  if step < cfg.warmup:
    return cfg.lr * (step + 1) / cfg.warmup
  if cfg.lr_schedule == "constant":
    return cfg.lr
  progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
  return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


def evaluate(model, group, cfg: TrainConfig, ks: list[int], device, seed: int) -> dict:
  rng = np.random.default_rng(seed)
  with runtime.amp_ctx(device, runtime.resolve_amp(cfg.amp, device)):
    return _evaluate(model, group, cfg, ks, device, rng)


def pilot_lr(cfg: TrainConfig) -> float:
  """lr of the best cell in the pilot experiment for the same model: highest k*, then lowest final loss."""
  best = None
  for f in (RUNS_DIR / "strand_b" / cfg.lr_from).glob("*/final.json"):
    c = json.loads((f.parent / "config.json").read_text())
    if c.get("pretrained") != cfg.pretrained or c.get("init") != cfg.init:
      continue
    rows = (f.parent / "metrics.jsonl").read_text().splitlines()
    key = (json.loads(f.read_text())["k_star"], -json.loads(rows[-1])["loss"] if rows else 0.0, -c["lr"])
    if best is None or key > best[0]:
      best = (key, c["lr"])
  if best is None:
    raise FileNotFoundError(f"no lr pilot for {cfg.pretrained} ({cfg.init}) under {cfg.lr_from}")
  return best[1]


def build_model(cfg: TrainConfig, vocab: Vocab):
  if cfg.pretrained:
    from ttc_reasoning.strand_b.models.pretrained import PretrainedLM

    return PretrainedLM(cfg.pretrained, vocab.size, init=cfg.init, grad_ckpt=cfg.grad_ckpt, revision=cfg.revision,
                        shape=cfg.qwen_shape or None), None
  model_cfg = ModelConfig(
    vocab_size=vocab.size,
    n_layers=cfg.n_layers,
    d_model=cfg.d_model,
    n_heads=cfg.n_heads,
    head_dim=cfg.head_dim,
    d_ff_mult=cfg.d_ff_mult,
    d_ff=cfg.d_ff or None,
    n_unique=cfg.n_unique,
    inject=cfg.inject and cfg.n_unique > 0,
    loop_emb=cfg.loop_emb,
    res_scale=cfg.loop_res_scale,
    max_len=seq_len(cfg.fmt, max(cfg.k_train_max, *cfg.eval_ks)) + 8,
    pos=cfg.pos,  # ty:ignore
  )
  return Transformer(model_cfg), model_cfg


def save_model(model, model_cfg, path: Path, dtype: str = "fp32") -> None:
  sd = model.state_dict()
  if dtype == "bf16":
    sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()}
  if model_cfg is None:
    torch.save({"hf": model.ckpt_meta(), "state_dict": sd}, path)
  else:
    torch.save({"model_cfg": asdict(model_cfg), "state_dict": sd}, path)


def _evaluate(model, group, cfg: TrainConfig, ks: list[int], device, rng) -> dict:
  curve = {k: accuracy_at_k(model, group, cfg.fmt, k, cfg.eval_n, rng, device) for k in ks}  # ty:ignore
  out = {"acc": curve, "k_star": k_star(curve)}
  if cfg.fmt in ("cot", "cot_echo"):
    out["step_p"] = cot_step_reliability(model, group, min(16, max(ks)), cfg.eval_n, rng, device, cfg.fmt)
    # the same premise check at the longest evaluated k: in cot, s_i needs x_i from k + 1 positions back even
    # under teacher forcing, so cot vs cot_echo here separates long-range retrieval from composition
    if max(ks) > 16:
      out["step_p_kmax"] = {
        "k": max(ks),
        "p": cot_step_reliability(model, group, max(ks), cfg.eval_n, rng, device, cfg.fmt),
      }
  return out


def train(cfg: TrainConfig, device=None, out_dir: Path | None = None) -> dict:
  from dataclasses import replace

  seed_everything(cfg.seed)
  device = torch.device(device) if device is not None else get_device()
  amp = runtime.resolve_amp(cfg.amp, device)
  runtime.configure(device, amp)
  if cfg.lr_from:
    cfg = replace(cfg, lr=pilot_lr(cfg))
  group = get_group(cfg.group)
  vocab = Vocab(group.order)
  model, model_cfg = build_model(cfg, vocab)
  if cfg.init_from:
    model.load_state_dict(torch.load(RUNS_DIR / cfg.init_from, map_location="cpu", weights_only=False)["state_dict"])
  model = model.to(device)
  opt = runtime.make_optimizer(model.parameters(), cfg.lr, cfg.weight_decay, device)
  loss_fn = runtime.maybe_compile(model.loss, runtime.resolve_flag(cfg.compile, device) and not cfg.loop_sample)
  fast = runtime.resolve_flag(cfg.fast_data, device)
  rng = np.random.default_rng(cfg.seed)
  loop_rng = np.random.default_rng(cfg.seed + 1)  # separate stream: batches match the fixed-loop cell
  if cfg.n_unique:
    assert cfg.n_layers % cfg.n_unique == 0
  loops = cfg.n_layers // cfg.n_unique if cfg.n_unique else 1

  out_dir = out_dir or RUNS_DIR / "strand_b" / "b1" / cfg.name()
  out_dir.mkdir(parents=True, exist_ok=True)
  ckpt = runtime.Checkpointer(out_dir, cfg.ckpt_every_s, cfg.ckpt_overwrite)
  k_cur = cfg.k_start if cfg.curriculum else cfg.k_train_max
  last_advance, stop_reason = 0, "budget"
  lr_scale, drops_used, start, elapsed0 = 1.0, 0, 0, 0.0
  tokens = 0
  state = ckpt.load(device)
  if state is not None:
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    runtime.set_rng_state(state["rng"], rng=rng, loop_rng=loop_rng)
    k_cur, last_advance, lr_scale, drops_used = state["k_cur"], state["last_advance"], state["lr_scale"], state["drops"]
    start, elapsed0, tokens = state["step"], state["elapsed"], state.get("tokens", 0)
    print(json.dumps({"resumed": str(out_dir), "step": start, "k_cur": k_cur}), flush=True)
  else:
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "params": model.num_params()}, indent=2))
  log = runtime.open_log(out_dir / "metrics.jsonl", start if state is not None else None)

  t0 = time.perf_counter() - elapsed0
  step = start - 1
  snap_steps = set(cfg.snapshot_steps)

  def snapshot(n: int) -> None:
    snap = out_dir / "snapshots" / f"step{n:06d}.pt"
    snap.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": {k: v.detach().float().cpu() for k, v in model.state_dict().items()},
                "step": n, "k_cur": k_cur, "tokens": tokens, "lr_scale": lr_scale}, snap)

  if start == 0 and 0 in snap_steps:  # the initialisation
    snapshot(0)
  for step in range(start, cfg.steps):
    for g in opt.param_groups:
      g["lr"] = lr_at(step, cfg) * lr_scale
    batch_size = max(8, cfg.tokens_per_batch // seq_len(cfg.fmt, k_cur))
    if fast:
      batch = sample_batch_fast(group, cfg.fmt, batch_size, 1, k_cur, rng)  # ty:ignore
    else:
      batch = sample_batch(group, cfg.fmt, batch_size, 1, k_cur, rng)  # ty:ignore
    batch = runtime.to_device(batch, device)
    tokens += batch["input_ids"].numel()
    if cfg.loop_sample:
      model.depth = cfg.n_unique * int(loop_rng.integers(max(1, loops // 2), 2 * loops + 1))
    chunks = runtime.micro_batches(batch["input_ids"], batch["labels"], cfg.micro_batch_tokens)
    for ids, labels in chunks:
      with runtime.amp_ctx(device, amp):
        loss = loss_fn(ids, labels) / len(chunks)
      loss.backward()
    loss = loss * len(chunks)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if cfg.n_unique:
      model.depth = cfg.n_layers
    if step + 1 in snap_steps:
      snapshot(step + 1)

    if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
      # monitoring only (curriculum and final k* do not read it), so skip ks far beyond the current stage
      ks = [k for k in cfg.eval_ks if k <= min(cfg.k_train_max, cfg.eval_k_factor * k_cur)]
      ev = evaluate(model, group, cfg, ks, device, seed=10_000 + step) if cfg.monitor else {}
      row = {
        "step": step + 1,
        "loss": loss.item(),
        "k_cur": k_cur,
        "lr": round(lr_at(step, cfg) * lr_scale, 7),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        **ev,
      }
      log.write(json.dumps(row) + "\n")
      log.flush()
      print(json.dumps(row), flush=True)
      with runtime.amp_ctx(device, amp):
        acc_cur = accuracy_at_k(model, group, cfg.fmt, k_cur, cfg.eval_n, np.random.default_rng(step), device)  # ty:ignore
      if acc_cur >= cfg.curriculum_threshold:
        if k_cur >= cfg.k_train_max:
          stop_reason = "complete"
          break
        k_cur = min(cfg.k_train_max, math.ceil(k_cur * cfg.curriculum_growth))
        last_advance, lr_scale, drops_used = step, 1.0, 0
      elif step - last_advance >= cfg.stage_patience + drops_used * cfg.lr_drop_patience:
        if drops_used == cfg.lr_drops:
          stop_reason = "plateau"
          break
        drops_used += 1
        lr_scale *= cfg.lr_drop_factor
      if cfg.max_time_s and time.perf_counter() - t0 >= cfg.max_time_s:
        stop_reason = "time"
        break
      if cfg.max_tokens and tokens >= cfg.max_tokens:
        stop_reason = "tokens"
        break
      if ckpt.due():
        ckpt.save({
          "model": model.state_dict(),
          "opt": opt.state_dict(),
          "rng": runtime.rng_state(rng=rng, loop_rng=loop_rng),
          "step": step + 1,
          "k_cur": k_cur,
          "last_advance": last_advance,
          "lr_scale": lr_scale,
          "drops": drops_used,
          "elapsed": time.perf_counter() - t0,
          "tokens": tokens,
        })

  final = evaluate(model, group, cfg, cfg.eval_ks, device, seed=999_999)
  final.update({
    "name": cfg.name(),
    "params": model.num_params(),
    "train_s": round(time.perf_counter() - t0, 1),
    "steps_run": step + 1,
    "tokens": tokens,
    "stop_reason": stop_reason,
    "k_cur_final": k_cur,
    "lr": cfg.lr,
  })
  if cfg.n_unique:
    # test-time loop scaling: same weights, more or fewer loops
    final["loops"] = {}
    for m in cfg.eval_loop_mults:
      r = max(1, round(loops * m))
      model.depth = cfg.n_unique * r
      ev = evaluate(model, group, cfg, cfg.eval_ks, device, seed=999_999)
      final["loops"][r] = {"acc": ev["acc"], "k_star": ev["k_star"]}
    model.depth = cfg.n_layers
  if cfg.save_model:
    save_model(model, model_cfg, out_dir / "model.pt", cfg.save_dtype)
  (out_dir / "final.json").write_text(json.dumps(final, indent=2))
  ckpt.clear()
  log.close()
  return final


def main() -> None:
  ap = argparse.ArgumentParser()
  for f, default in asdict(TrainConfig()).items():
    flag = "--" + f.replace("_", "-")
    if isinstance(default, bool):
      ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
    elif isinstance(default, list):
      ap.add_argument(flag, type=type(default[0]) if default else int, nargs="+", default=default)
    else:
      ap.add_argument(flag, type=type(default), default=default)
  ap.add_argument("--device", default=None)
  args = vars(ap.parse_args())
  device = get_device(args.pop("device"))
  print(json.dumps(train(TrainConfig(**args), device=device), indent=2))


if __name__ == "__main__":
  main()
