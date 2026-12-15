"""D-int arm: stepwise internalisation of CoT (after Deng et al. 2024), scored as a direct model.

Starts from the Stage-1 CoT checkpoint of the same (group, depth, width, pos, seed) cell. The parent
format is the better of cot / cot_echo by k* (tie: cot, which is closer to direct). Training sequences
are the parent format with the first `removed` steps deleted (`encode_dint`), so every k <= removed
is already direct and longer k keep a CoT suffix. Lengths are uniform in [1, k_window * removed]:
about half the batch is direct, the rest partially internalised. (Uniform over the full range makes
the direct share ~removed/k_max and internalisation stalls.) This mirrors arm D's length curriculum. `removed` follows the same curriculum and stopping
rule as the B1 trainer: x1.5 when direct accuracy at k = removed reaches the threshold; plateau after
`stage_patience` plus `lr_drops` windows; complete at k_train_max. The optimiser is reset on each
advance, as in the original method. k* is direct-format k*, from the same evaluation as arm D.

The budget is the parent's CoT training plus up to `steps` more, so D-int gets more training than D.
That favours H_A, which is the conservative direction for the B-C1 decision rule.

Runtime, checkpoint/resume and Tier P parents (`pretrained`, `init`) work as in the B1 trainer.

  python -m ttc_reasoning.strand_b.train.dint --group A5 --n-layers 4 --pos nope --seed 0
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
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k, k_star
from ttc_reasoning.strand_b.models.pretrained import load_model
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import sample_batch
from ttc_reasoning.strand_b.train import runtime
from ttc_reasoning.strand_b.train.trainer import TrainConfig, save_model


class MissingParent(FileNotFoundError):
  """The CoT parent checkpoint does not exist yet (the grid runner defers the cell)."""


@dataclass
class DIntConfig:
  group: str = "A5"
  n_layers: int = 4
  d_model: int = 128
  n_heads: int = 2
  pos: str = "rope"
  k_train_max: int = 128
  seed: int = 0
  parent_experiment: str = "b1_main"
  parent_fmt: str = "auto"  # auto | cot | cot_echo
  removed_start: int = 1
  removal_growth: float = 1.5
  removal_step: int = 0  # > 0: linear schedule, removed += removal_step per advance (Deng et al.'s schedule), not x growth
  k_window: float = 2.0
  threshold: float = 0.95
  smooth_lambda: float = 4.0
  reset_optimizer: bool = True
  stage_patience: int = 6000
  lr_drops: int = 2
  lr_drop_factor: float = 0.2
  lr_drop_patience: int = 3000
  steps: int = 80000
  tokens_per_batch: int = 16384
  lr: float = 1e-3
  weight_decay: float = 0.01
  warmup: int = 200
  grad_clip: float = 1.0
  eval_every: int = 1000
  eval_n: int = 512
  eval_ks: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
  run_name: str = ""
  amp: str = "none"
  compile: str = "auto"
  micro_batch_tokens: int = 0
  ckpt_every_s: float = 900.0
  max_time_s: float = 0.0
  max_tokens: float = 0.0  # > 0: stop with reason "tokens" after this many training tokens (hardware-independent cap)
  pretrained: str = ""
  init: str = "pretrained"

  def name(self) -> str:
    amp = "_bf16" if self.amp == "bf16" else ""
    amp += f"_lin{self.removal_step}" if self.removal_step else ""
    if self.pretrained:
      short = self.pretrained.split("/")[-1]
      return self.run_name or f"{self.group}_dint_{short}_{self.init}_k{self.k_train_max}_s{self.seed}{amp}"
    return self.run_name or (
      f"{self.group}_dint_L{self.n_layers}_d{self.d_model}_{self.pos}_k{self.k_train_max}_s{self.seed}{amp}"
    )

  def parent_dir(self, fmt: str) -> Path:
    parent = TrainConfig(
      group=self.group,
      fmt=fmt,
      n_layers=self.n_layers,
      d_model=self.d_model,
      n_heads=self.n_heads,
      pos=self.pos,
      k_train_max=self.k_train_max,
      seed=self.seed,
      pretrained=self.pretrained,
      init=self.init,
      amp=self.amp,
    )
    return RUNS_DIR / "strand_b" / self.parent_experiment / parent.name()

  def resolve_parent(self) -> str:
    if self.parent_fmt != "auto":
      return self.parent_fmt
    for f in ("cot", "cot_echo"):
      if not (self.parent_dir(f) / "final.json").exists():
        raise MissingParent(self.parent_dir(f))
    ks = {f: json.loads((self.parent_dir(f) / "final.json").read_text())["k_star"] for f in ("cot", "cot_echo")}
    return "cot" if ks["cot"] >= ks["cot_echo"] else "cot_echo"


def next_removed(cfg: DIntConfig, removed: int) -> int:
  return removed + cfg.removal_step if cfg.removal_step else math.ceil(removed * cfg.removal_growth)


def max_seq_len(parent: str, k_max: int, removed: int) -> int:
  steps_left = max(0, k_max - removed)
  return k_max + 3 + (1 if parent == "cot" else 2) * steps_left if steps_left else k_max + 4


def direct_curve(model, group, ks, n, device, seed, amp=None) -> dict[int, float]:
  rng = np.random.default_rng(seed)
  with runtime.amp_ctx(device, amp):
    return {k: accuracy_at_k(model, group, "direct", k, n, rng, device) for k in ks}


def train(cfg: DIntConfig, device=None, out_dir: Path | None = None) -> dict:
  seed_everything(cfg.seed)
  device = torch.device(device) if device is not None else get_device()
  amp = runtime.resolve_amp(cfg.amp, device)
  runtime.configure(device, amp)
  group = get_group(cfg.group)
  parent = cfg.resolve_parent()
  parent_path = cfg.parent_dir(parent) / "model.pt"
  if not (cfg.parent_dir(parent) / "final.json").exists():
    raise MissingParent(parent_path)
  model = load_model(parent_path, device)
  model.float()  # parents may be stored in bf16; training keeps fp32 master weights
  model_cfg = None if cfg.pretrained else torch.load(parent_path, map_location="cpu", weights_only=False)["model_cfg"]
  loss_fn = runtime.maybe_compile(model.loss, runtime.resolve_flag(cfg.compile, device))

  def new_opt():
    return runtime.make_optimizer(model.parameters(), cfg.lr, cfg.weight_decay, device)

  opt = new_opt()
  rng = np.random.default_rng(cfg.seed)

  out_dir = out_dir or RUNS_DIR / "strand_b" / "b1_dint" / cfg.name()
  out_dir.mkdir(parents=True, exist_ok=True)
  ckpt = runtime.Checkpointer(out_dir, cfg.ckpt_every_s)
  removed = cfg.removed_start
  last_advance, since_reset, stop_reason = 0, 0, "budget"
  lr_scale, drops_used, start, elapsed0 = 1.0, 0, 0, 0.0
  tokens = 0
  state = ckpt.load(device)
  if state is not None:
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    runtime.set_rng_state(state["rng"], rng=rng)
    removed, last_advance, since_reset = state["removed"], state["last_advance"], state["since_reset"]
    lr_scale, drops_used, start, elapsed0 = state["lr_scale"], state["drops"], state["step"], state["elapsed"]
    tokens = state.get("tokens", 0)
    print(json.dumps({"resumed": str(out_dir), "step": start, "removed": removed}), flush=True)
  else:
    (out_dir / "config.json").write_text(
      json.dumps({**asdict(cfg), "parent": parent, "params": model.num_params()}, indent=2)
    )
  log = runtime.open_log(out_dir / "metrics.jsonl", start if state is not None else None)

  t0 = time.perf_counter() - elapsed0
  step = start - 1
  for step in range(start, cfg.steps):
    warm = min(1.0, (since_reset + 1) / cfg.warmup)  # re-warm after each optimiser reset
    for g in opt.param_groups:
      g["lr"] = cfg.lr * warm * lr_scale
    k_hi = min(cfg.k_train_max, math.ceil(cfg.k_window * removed))
    batch_size = max(8, cfg.tokens_per_batch // max_seq_len(parent, k_hi, removed))
    batch = sample_batch(group, parent, batch_size, 1, k_hi, rng, removed=removed, smooth_lambda=cfg.smooth_lambda)
    batch = runtime.to_device(batch, device)
    tokens += batch["input_ids"].numel()
    chunks = runtime.micro_batches(batch["input_ids"], batch["labels"], cfg.micro_batch_tokens)
    for ids, labels in chunks:
      with runtime.amp_ctx(device, amp):
        loss = loss_fn(ids, labels) / len(chunks)
      loss.backward()
    loss = loss * len(chunks)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    opt.step()
    opt.zero_grad(set_to_none=True)
    since_reset += 1

    if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
      ks = [k for k in cfg.eval_ks if k <= min(cfg.k_train_max, 2 * removed)]
      curve = direct_curve(model, group, ks, cfg.eval_n, device, seed=10_000 + step, amp=amp)
      row = {
        "step": step + 1,
        "loss": loss.item(),
        "removed": removed,
        "lr": round(cfg.lr * warm * lr_scale, 7),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "acc": curve,
        "k_star": k_star(curve),
      }
      log.write(json.dumps(row) + "\n")
      log.flush()
      print(json.dumps(row), flush=True)
      k_gate = min(removed, cfg.k_train_max)
      with runtime.amp_ctx(device, amp):
        acc_gate = accuracy_at_k(model, group, "direct", k_gate, cfg.eval_n, np.random.default_rng(step), device)
      if acc_gate >= cfg.threshold:
        if removed >= cfg.k_train_max:
          stop_reason = "complete"
          break
        nxt = next_removed(cfg, removed)
        removed = min(cfg.k_train_max, nxt)
        last_advance, lr_scale, drops_used = step, 1.0, 0
        if cfg.reset_optimizer:
          opt, since_reset = new_opt(), 0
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
          "rng": runtime.rng_state(rng=rng),
          "step": step + 1,
          "removed": removed,
          "last_advance": last_advance,
          "since_reset": since_reset,
          "lr_scale": lr_scale,
          "drops": drops_used,
          "elapsed": time.perf_counter() - t0,
          "tokens": tokens,
        })

  acc = direct_curve(model, group, cfg.eval_ks, cfg.eval_n, device, seed=999_999, amp=amp)
  final = {
    "acc": acc,
    "k_star": k_star(acc),
    "name": cfg.name(),
    "parent": parent,
    "params": model.num_params(),
    "train_s": round(time.perf_counter() - t0, 1),
    "steps_run": step + 1,
    "tokens": tokens,
    "stop_reason": stop_reason,
    "k_cur_final": removed,
  }
  if model_cfg is None:
    save_model(model, None, out_dir / "model.pt")
  else:
    torch.save({"model_cfg": model_cfg, "state_dict": model.state_dict()}, out_dir / "model.pt")
  (out_dir / "final.json").write_text(json.dumps(final, indent=2))
  ckpt.clear()
  log.close()
  return final


def main() -> None:
  ap = argparse.ArgumentParser()
  for f, default in asdict(DIntConfig()).items():
    flag = "--" + f.replace("_", "-")
    if isinstance(default, bool):
      ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
    elif isinstance(default, list):
      ap.add_argument(flag, type=int, nargs="+", default=default)
    else:
      ap.add_argument(flag, type=type(default), default=default)
  ap.add_argument("--device", default=None)
  args = vars(ap.parse_args())
  device = get_device(args.pop("device"))
  print(json.dumps(train(DIntConfig(**args), device=device), indent=2))


if __name__ == "__main__":
  main()
