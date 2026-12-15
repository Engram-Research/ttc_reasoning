"""B5 trainer (B-C6 a and c): one (task, format, architecture, seed) cell on an extrapolation task (tasks/extrap.py).

Same model, runtime, curriculum and stop rules as the B1 trainer (train/trainer.py): lengths uniform over
[1, k_cur], k_cur grows x curriculum_growth when accuracy on the training distribution at k_cur reaches the
threshold, and the run stops on complete / plateau (patience, then lr drops) / budget / tokens / time.
Accuracy is always from the model's own greedy generation (the whole trace in CoT formats, every answer
token for T6); an answer counts only if all of its tokens are right.

The final eval scores every novelty split of the task at eval_ks <= k_train_max and at N2 lengths
(1.5x and 2x the longest trained length), and reports per split k* and retention (acc / acc on n1 at the
same k). T3 also reports fact recall (the one-hop facts the queries must retrieve).

  python -m ttc_reasoning.strand_b.train.grid configs/strand_b/bc6c_t6.yaml
"""

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ttc_reasoning.common.device import get_device, seed_everything
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.eval.kstar import k_star
from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer
from ttc_reasoning.strand_b.tasks.extrap import ExtrapTask, KHop, get_task
from ttc_reasoning.strand_b.train import runtime
from ttc_reasoning.strand_b.train.trainer import lr_at


@dataclass
class ExtrapConfig:
  task: str = "T4"  # T3 | T4 | T6
  fmt: str = "cot"
  n_layers: int = 4
  d_model: int = 128
  n_heads: int = 2
  pos: str = "rope"
  k_train_max: int = 32
  control_frac: float = 0.0  # N4 positive control (T3/T4: backward queries; T6: A5 words) in training
  short_frac: float = 0.0  # T6: share of each batch that is S7 words of length 1..short_k (step-rule teaching)
  short_k: int = 2  # T6
  min_steps: int = 0  # no "complete" stop before this many steps (training continues at k_train_max)
  fact_frac: float = 0.25  # T3: share of each batch that is fact documents
  n_entities: int = 64  # T3
  n_relations: int = 8  # T3
  world_seed: int = 0  # T3: the fact world (fixed across seeds, so seeds vary training only)
  n_states: int = 6  # T4
  n_symbols: int = 4  # T4
  curriculum: bool = True
  k_start: int = 2
  curriculum_threshold: float = 0.95
  curriculum_growth: float = 1.5
  stage_patience: int = 6000
  lr_drops: int = 2
  lr_drop_factor: float = 0.2
  lr_drop_patience: int = 3000
  steps: int = 80000
  tokens_per_batch: int = 32768
  lr: float = 1e-3
  lr_schedule: str = "constant"
  weight_decay: float = 0.01
  warmup: int = 200
  grad_clip: float = 1.0
  eval_every: int = 500
  eval_n: int = 512
  eval_ks: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 6, 8, 12, 16, 24, 32])
  n2_factors: list[float] = field(default_factory=lambda: [1.5, 2.0])
  seed: int = 0
  run_name: str = ""
  amp: str = "none"
  compile: str = "auto"
  micro_batch_tokens: int = 0
  ckpt_every_s: float = 900.0
  ckpt_overwrite: bool = False
  max_time_s: float = 0.0
  max_tokens: float = 0.0
  save_model: bool = True

  def name(self) -> str:
    ctl = f"_ctl{self.control_frac:g}" if self.control_frac else ""
    ctl += f"_sh{self.short_frac:g}k{self.short_k}" if self.short_frac else ""
    ctl += f"_min{self.min_steps}" if self.min_steps else ""
    amp = "_bf16" if self.amp == "bf16" else ""
    return self.run_name or (
      f"{self.task}_{self.fmt}_L{self.n_layers}_d{self.d_model}_{self.pos}_k{self.k_train_max}{ctl}_s{self.seed}{amp}"
    )

  def make_task(self) -> ExtrapTask:
    if self.task == "T3":
      return get_task(
        "T3",
        n_entities=self.n_entities,
        n_relations=self.n_relations,
        control_frac=self.control_frac,
        world_seed=self.world_seed,
      )
    if self.task == "T4":
      return get_task("T4", n_states=self.n_states, n_symbols=self.n_symbols, control_frac=self.control_frac)
    return get_task("T6", control_frac=self.control_frac, short_frac=self.short_frac, short_k=self.short_k)


def sample_train(task: ExtrapTask, cfg: ExtrapConfig, k_cur: int, rng) -> dict[str, torch.Tensor]:
  """A padded batch of about tokens_per_batch tokens, lengths uniform in [1, k_cur] (T3: plus fact documents)."""
  seq = task.seq_len(cfg.fmt, k_cur)
  b = max(8, cfg.tokens_per_batch // seq)
  parts = []
  n_fact = int(round(b * cfg.fact_frac)) if isinstance(task, KHop) else 0
  if n_fact:
    parts.append(task.facts(n_fact, rng))
  n_short = int(round(b * getattr(task, "short_frac", 0.0)))
  if n_short:  # T6 step-rule teaching: short words over all of S7
    sk = rng.integers(1, task.short_k + 1, size=n_short)  # ty:ignore
    for k in np.unique(sk):
      parts.append(task.sample("S7", cfg.fmt, int(k), int((sk == k).sum()), rng))
  ks = rng.integers(1, k_cur + 1, size=b - n_fact - n_short)
  for k in np.unique(ks):
    parts.append(task.sample("train", cfg.fmt, int(k), int((ks == k).sum()), rng))
  width = max(p.shape[1] + t.shape[1] for p, t in parts)
  pad = task.special("PAD")
  ids = np.full((b, width), pad, dtype=np.int64)
  labels = np.full((b, width), -100, dtype=np.int64)
  r = 0
  for p, t in parts:
    n, P, T = len(p), p.shape[1], t.shape[1]
    ids[r : r + n, :P], ids[r : r + n, P : P + T] = p, t
    labels[r : r + n, P - 1 : P + T - 1] = np.where(t == pad, -100, t)  # position j predicts token j + 1
    r += n
  return {"input_ids": torch.from_numpy(ids), "labels": torch.from_numpy(labels)}


@torch.no_grad()
def accuracy(
  model, task: ExtrapTask, split: str, fmt: str, k: int, n: int, rng, device, batch_size: int = 256
) -> float:
  model.eval()
  prompt, target = task.sample(split, fmt, k, n, rng)
  a, P = task.answer_len, prompt.shape[1]
  # the answer is the a tokens before each row's first EOS (rows of variable-length tasks are PAD-filled after EOS;
  # for fixed-length tasks this is target[:, -1 - a : -1], as before)
  eos = (target == task.special("EOS")).argmax(1)
  cols = eos[:, None] - a + np.arange(a)[None, :]
  want = np.take_along_axis(target, cols, 1)
  correct = 0
  for i in range(0, n, batch_size):
    ids = torch.tensor(prompt[i : i + batch_size], device=device)
    gen = model.greedy_extend(ids, target.shape[1] - 1, task.n_cls)[:, P:].cpu().numpy()
    out = np.take_along_axis(gen, cols[i : i + batch_size], 1)
    correct += int((out == want[i : i + batch_size]).all(1).sum())
  model.train()
  return correct / n


@torch.no_grad()
def fact_recall(model, task: KHop, n: int, rng, device) -> float:
  model.eval()
  p, t = task.facts(n, rng)
  pred = model(torch.tensor(p, device=device))[:, -1, : task.n_cls].argmax(-1).cpu().numpy()
  model.train()
  return float((pred == t[:, 0]).mean())


def train(cfg: ExtrapConfig, device=None, out_dir: Path | None = None) -> dict:
  seed_everything(cfg.seed)
  device = torch.device(device) if device is not None else get_device()
  amp = runtime.resolve_amp(cfg.amp, device)
  runtime.configure(device, amp)
  task = cfg.make_task()
  k_long = max(cfg.k_train_max, *cfg.eval_ks)
  k_long = math.ceil(k_long * max(cfg.n2_factors, default=1.0))
  model_cfg = ModelConfig(
    vocab_size=task.vocab_size,
    n_layers=cfg.n_layers,
    d_model=cfg.d_model,
    n_heads=cfg.n_heads,
    max_len=task.seq_len(cfg.fmt, k_long) + 8,
    pos=cfg.pos,  # ty:ignore
  )
  model = Transformer(model_cfg).to(device)
  opt = runtime.make_optimizer(model.parameters(), cfg.lr, cfg.weight_decay, device)
  loss_fn = runtime.maybe_compile(model.loss, runtime.resolve_flag(cfg.compile, device))
  rng = np.random.default_rng(cfg.seed)

  out_dir = out_dir or RUNS_DIR / "strand_b" / "b5" / cfg.name()
  out_dir.mkdir(parents=True, exist_ok=True)
  ckpt = runtime.Checkpointer(out_dir, cfg.ckpt_every_s, cfg.ckpt_overwrite)
  k_cur = cfg.k_start if cfg.curriculum else cfg.k_train_max
  last_advance, stop_reason, lr_scale, drops_used, start, elapsed0, tokens = 0, "budget", 1.0, 0, 0, 0.0, 0
  state = ckpt.load(device)
  if state is not None:
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    runtime.set_rng_state(state["rng"], rng=rng)
    k_cur, last_advance, lr_scale, drops_used = state["k_cur"], state["last_advance"], state["lr_scale"], state["drops"]
    start, elapsed0, tokens = state["step"], state["elapsed"], state["tokens"]
    print(json.dumps({"resumed": str(out_dir), "step": start, "k_cur": k_cur}), flush=True)
  else:
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "params": model.num_params()}, indent=2))
  log = runtime.open_log(out_dir / "metrics.jsonl", start if state is not None else None)

  def ev(split: str, k: int, seed) -> float:
    with runtime.amp_ctx(device, amp):
      return accuracy(model, task, split, cfg.fmt, k, cfg.eval_n, np.random.default_rng(seed), device)

  t0 = time.perf_counter() - elapsed0
  step = start - 1
  for step in range(start, cfg.steps):
    for g in opt.param_groups:
      g["lr"] = lr_at(step, cfg) * lr_scale  # ty:ignore
    batch = runtime.to_device(sample_train(task, cfg, k_cur, rng), device)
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

    if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
      ks = [k for k in cfg.eval_ks if k <= min(cfg.k_train_max, 2 * k_cur)]
      curve = {k: ev("train", k, [10_000 + step, k]) for k in ks}
      row = {
        "step": step + 1,
        "loss": loss.item(),
        "k_cur": k_cur,
        "lr": round(lr_at(step, cfg) * lr_scale, 7),  # ty:ignore
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "acc": curve,
        "k_star": k_star(curve),
      }
      log.write(json.dumps(row) + "\n")
      log.flush()
      print(json.dumps(row), flush=True)
      if ev("train", k_cur, step) >= cfg.curriculum_threshold:
        if k_cur >= cfg.k_train_max:
          if step + 1 >= cfg.min_steps:
            stop_reason = "complete"
            break
        else:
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
          "rng": runtime.rng_state(rng=rng),
          "step": step + 1,
          "k_cur": k_cur,
          "last_advance": last_advance,
          "lr_scale": lr_scale,
          "drops": drops_used,
          "elapsed": time.perf_counter() - t0,
          "tokens": tokens,
        })

  n2 = sorted({math.ceil(k_cur * f) for f in cfg.n2_factors} - set(cfg.eval_ks))
  ks = sorted({k for k in cfg.eval_ks if k <= cfg.k_train_max} | set(n2))
  splits = ("train", *task.splits)
  acc = {s: {k: ev(s, k, [999_999, k]) for k in ks} for s in splits}
  ref = acc.get("n1") or acc["train"]
  final = {
    "acc": acc,
    "k_star": {s: k_star({k: a for k, a in c.items() if k <= cfg.k_train_max}) for s, c in acc.items()},
    "retention": {s: {k: (round(a / ref[k], 4) if ref[k] > 0 else None) for k, a in c.items()} for s, c in acc.items()},
    "n2_ks": n2,
    "name": cfg.name(),
    "params": model.num_params(),
    "train_s": round(time.perf_counter() - t0, 1),
    "steps_run": step + 1,
    "tokens": tokens,
    "stop_reason": stop_reason,
    "k_cur_final": k_cur,
  }
  if isinstance(task, KHop):
    final["fact_recall"] = fact_recall(model, task, cfg.eval_n, np.random.default_rng(999_999), device)
  if cfg.save_model:
    torch.save(
      {"model_cfg": asdict(model_cfg), "state_dict": model.state_dict(), "extrap_cfg": asdict(cfg)},
      out_dir / "model.pt",
    )
  (out_dir / "final.json").write_text(json.dumps(final, indent=2))
  ckpt.clear()
  log.close()
  return final
