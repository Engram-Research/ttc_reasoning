"""One model, two modes: every batch is half `direct`, half `think_echo` (by tokens), on the same task.

The two formats share the prompt BOS x_1 .. x_k SEP; a FILL tag after SEP, given at inference, selects the trace. The
final weights are scored in both modes, so the difference is the effect of the trace at inference time with the weights
fixed. Comparing the direct mode with a direct-only run shows whether trace training changes the direct skill.

Each mode has its own curriculum. The stopping rule is the B1 rule (train/trainer.py) with "advance" = either mode
advanced; a mode that passes at the cap is complete but stays in the batch. Each mode gets half the tokens of a step.
`final.json`: `modes` holds both curves; the top-level `k_star`/`acc` are those of the direct mode.
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.common.device import get_device, seed_everything
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, k_star
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, sample_batch, sample_batch_fast
from ttc_reasoning.strand_b.train import runtime
from ttc_reasoning.strand_b.train.trainer import TrainConfig, build_model, lr_at, save_model, seq_len

MODES = ("direct", "think_echo")


@dataclass
class BothConfig(TrainConfig):
  fmt: str = "both"


def train(cfg: BothConfig, device=None, out_dir: Path | None = None) -> dict:
  seed_everything(cfg.seed)
  device = torch.device(device) if device is not None else get_device()
  amp = runtime.resolve_amp(cfg.amp, device)
  runtime.configure(device, amp)
  group = get_group(cfg.group)
  model, model_cfg = build_model(cfg, Vocab(group.order))
  model = model.to(device)
  opt = runtime.make_optimizer(model.parameters(), cfg.lr, cfg.weight_decay, device)
  loss_fn = runtime.maybe_compile(model.loss, runtime.resolve_flag(cfg.compile, device))
  sample = sample_batch_fast if runtime.resolve_flag(cfg.fast_data, device) else sample_batch
  rng = np.random.default_rng(cfg.seed)

  out_dir = out_dir or RUNS_DIR / "strand_b" / "both" / cfg.name()
  out_dir.mkdir(parents=True, exist_ok=True)
  ckpt = runtime.Checkpointer(out_dir, cfg.ckpt_every_s, cfg.ckpt_overwrite)
  k_cur, done = {m: cfg.k_start for m in MODES}, {m: False for m in MODES}
  last_advance, lr_scale, drops, start, elapsed0, tokens = 0, 1.0, 0, 0, 0.0, 0
  stop_reason = "budget"
  state = ckpt.load(device)
  if state is not None:
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    runtime.set_rng_state(state["rng"], rng=rng)
    k_cur, done, last_advance, lr_scale = state["k_cur"], state["done"], state["last_advance"], state["lr_scale"]
    drops, start, elapsed0, tokens = state["drops"], state["step"], state["elapsed"], state["tokens"]
    print(json.dumps({"resumed": str(out_dir), "step": start, "k_cur": k_cur}), flush=True)
  else:
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "params": model.num_params()}, indent=2))
  log = runtime.open_log(out_dir / "metrics.jsonl", start if state is not None else None)

  def curves(ks: dict, seed: int) -> dict:
    out = {}
    with runtime.amp_ctx(device, amp):
      for m in MODES:  # same seed for both modes: they are scored on the same words
        r = np.random.default_rng(seed)
        acc = {k: accuracy_at_k(model, group, m, k, cfg.eval_n, r, device) for k in ks[m]}  # ty:ignore
        out[m] = {"acc": acc, "k_star": k_star(acc)}
    return out

  t0 = time.perf_counter() - elapsed0
  step = start - 1
  for step in range(start, cfg.steps):
    for g in opt.param_groups:
      g["lr"] = lr_at(step, cfg) * lr_scale
    losses = {}
    for m in MODES:
      n = max(8, cfg.tokens_per_batch // 2 // seq_len(m, k_cur[m]))
      batch = runtime.to_device(sample(group, m, n, 1, k_cur[m], rng), device)  # ty:ignore
      tokens += batch["input_ids"].numel()
      with runtime.amp_ctx(device, amp):
        loss = loss_fn(batch["input_ids"], batch["labels"]) / 2
      loss.backward()
      losses[m] = loss.detach() * 2
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    opt.step()
    opt.zero_grad(set_to_none=True)

    if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
      ks = {m: [k for k in cfg.eval_ks if k <= min(cfg.k_train_max, cfg.eval_k_factor * k_cur[m])] for m in MODES}
      row = {"step": step + 1, "loss": {m: v.item() for m, v in losses.items()}, "k_cur": dict(k_cur), "tokens": tokens,
             "lr": round(lr_at(step, cfg) * lr_scale, 7), "elapsed_s": round(time.perf_counter() - t0, 1),
             **({"modes": curves(ks, 10_000 + step)} if cfg.monitor else {})}
      log.write(json.dumps(row) + "\n")
      log.flush()
      print(json.dumps(row), flush=True)
      advanced = False
      for m in MODES:
        if done[m]:
          continue
        with runtime.amp_ctx(device, amp):
          acc = accuracy_at_k(model, group, m, k_cur[m], cfg.eval_n, np.random.default_rng(step), device)  # ty:ignore
        if acc >= cfg.curriculum_threshold:
          advanced = True
          done[m] = k_cur[m] >= cfg.k_train_max
          k_cur[m] = min(cfg.k_train_max, math.ceil(k_cur[m] * cfg.curriculum_growth))
      if all(done.values()):
        stop_reason = "complete"
        break
      if advanced:
        last_advance, lr_scale, drops = step, 1.0, 0
      elif step - last_advance >= cfg.stage_patience + drops * cfg.lr_drop_patience:
        if drops == cfg.lr_drops:
          stop_reason = "plateau"
          break
        drops += 1
        lr_scale *= cfg.lr_drop_factor
      if ckpt.due():
        ckpt.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": runtime.rng_state(rng=rng),
                   "step": step + 1, "k_cur": k_cur, "done": done, "last_advance": last_advance, "lr_scale": lr_scale,
                   "drops": drops, "elapsed": time.perf_counter() - t0, "tokens": tokens})

  modes = curves({m: cfg.eval_ks for m in MODES}, 999_999)
  final = {"name": cfg.name(), "params": model.num_params(), "modes": modes, **modes["direct"],
           "train_s": round(time.perf_counter() - t0, 1), "steps_run": step + 1, "tokens": tokens,
           "stop_reason": stop_reason, "k_cur_final": k_cur, "mode_complete": done, "lr": cfg.lr}
  if cfg.save_model:
    save_model(model, model_cfg, out_dir / "model.pt", cfg.save_dtype)
  (out_dir / "final.json").write_text(json.dumps(final, indent=2))
  ckpt.clear()
  log.close()
  return final
