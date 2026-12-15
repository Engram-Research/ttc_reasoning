"""Blend trainer: several groups in one transformer, per-group curricula, token budget.

Registered as `trainer: blend` in `train/grid.py`:

  python -m ttc_reasoning.strand_b.train.grid configs/strand_b/blend/stage1.yaml

Why a separate config/trainer: `TrainConfig` has one `group` and one scalar
`k_cur`, and stops on a step budget.  The blend experiment's independent
variables are the *per-group* curriculum, a *token* budget (so architectures
with different speeds are compared at equal data), and an arm that may use
several groups.  Half-measures (one scalar k for four groups) reproduce the
PSL27 starvation the suite exists to avoid.

Everything else is the repo's runtime: `train/runtime.py` for precision,
optimizer, checkpointing and log-replay; `train/trainer.save_model` for
`model.pt`; `grid.py` for the queue/lock/provenance protocol.

A run writes `config.json`, `metrics.jsonl`, `model.pt`, `final.json` under
`runs/strand_b/blend/<name>/`.  `final.json` keeps the repo's top-level
`k_star`/`acc`/`stop_reason` keys (for `results_table`) *and* a `groups` block
with every evaluated group's curve.  The primary horizon is greedy end-to-end
(`k_star`); the teacher-forced horizon is `k_star_tf`, and `step_p` is a
per-step diagnostic only.  Both are recorded explicitly rather than silently
choosing one.
"""
from __future__ import annotations

import json
import math
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ttc_reasoning.common.device import get_device, seed_everything
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.eval import blend_eval
from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer
from ttc_reasoning.strand_b.tasks.blend import (
  ALL_GROUPS, BLEND_W, BLEND_W_EQ, GROUPS4, VOCAB, BlendTask, eval_grid, sample_train_batches,
)
from ttc_reasoning.strand_b.train import runtime
from ttc_reasoning.strand_b.train.trainer import save_model

STOP = False


class MissingParent(Exception):
  """A continuation cell whose stage-1 model.pt is not written yet."""


def _sigterm(signum, frame):  # noqa: ARG001
  global STOP
  STOP = True


def _cell_name(stage: int, arm: str, n_layers: int, d_model: int, n_heads: int, head_dim: int,
               k_cap: int, seed: int) -> str:
  return f"s{stage}_{arm}_L{n_layers}d{d_model}_h{n_heads}x{head_dim}_k{k_cap}_s{seed}"


S1 = {
  "single_Z60": dict(groups=["Z60"], weights={"Z60": 1.0}, budget=800_000_000, eval_at=[400_000_000]),
  "single_S4": dict(groups=["S4"], weights={"S4": 1.0}, budget=800_000_000),
  "single_A5": dict(groups=["A5"], weights={"A5": 1.0}, budget=800_000_000, eval_at=[400_000_000]),
  "single_PSL27": dict(groups=["PSL27"], weights={"PSL27": 1.0}, budget=800_000_000),
  # 3.2B = 800M per group; periodic evals at 0.4B/1.6B give the k*(tokens) curve and
  # the matched-total / matched-per-group points without separate blend_short cells.
  "blend": dict(groups=GROUPS4, weights=BLEND_W_EQ, budget=3_200_000_000,
                eval_at=[400_000_000, 1_600_000_000]),
}
# Cross-training: 20k steps on two tasks at 50:50 tokens (or on A5 alone, the restart control), then 20k steps on A5.
XFER_TOKENS = 327_680_000  # 20k steps of 16384 tokens
S1.update({
  "mix_Z60_A5": dict(groups=["Z60", "A5"], weights={"Z60": 0.5, "A5": 0.5}, budget=XFER_TOKENS),
  "mix_S4_A5": dict(groups=["S4", "A5"], weights={"S4": 0.5, "A5": 0.5}, budget=XFER_TOKENS),
  "half_A5": dict(groups=["A5"], weights={"A5": 1.0}, budget=XFER_TOKENS),
})
XFER_INIT = {"A5_after_Z60_A5": "mix_Z60_A5", "A5_after_S4_A5": "mix_S4_A5", "A5_after_A5": "half_A5"}
S2 = {
  "tagged_routed": dict(fmt="routed", tagged=True, demos=0, route={"Z60": "no_think", "Z30": "no_think", "default": "think"},
                        eval_groups=GROUPS4),
  "icl_routed": dict(fmt="routed", tagged=False, demos=2, route={"Z60": "no_think", "Z30": "no_think", "default": "think"},
                     eval_groups=GROUPS4 + ["S5", "Z30", "D30"]),
  "icl_direct": dict(fmt="direct", tagged=False, demos=2, eval_groups=GROUPS4 + ["S5"]),
  # same prompt as icl_routed (no tag, 2 demos): the two arms differ only in routing
  "cot_all": dict(fmt="cot_echo", tagged=False, demos=2, eval_groups=GROUPS4),
  "ambig_direct": dict(fmt="direct", tagged=False, demos=0, eval_groups=GROUPS4),
}
S3_INIT = {"random": None, "blend_init": "blend", "z60_init": "single_Z60", "a5_init": "single_A5"}


@dataclass
class BlendConfig:
  stage: int = 1
  arm: str = ""
  groups: list[str] = field(default_factory=lambda: list(GROUPS4))
  fmt: str = "direct"
  tagged: bool = True
  demos: int = 0
  route: dict = field(default_factory=dict)
  group_weights: dict = field(default_factory=dict)
  eval_at_tokens: list[int] = field(default_factory=list)
  k_cap: int = 192
  k_start: int = 2
  token_budget: int = 400_000_000
  batch_tokens: int = 16_384
  # architecture (same names as TrainConfig)
  n_layers: int = 8
  d_model: int = 128
  n_heads: int = 2
  head_dim: int = 64
  d_ff_mult: int = 4
  pos: str = "rope"
  lr: float = 1e-3
  weight_decay: float = 0.01
  warmup: int = 200
  grad_clip: float = 1.0
  curriculum_threshold: float = 0.95
  curriculum_growth: float = 1.5
  patience_tokens: int = 0
  lr_drops: int = 0
  check_every_tokens: int = 16_384_000  # 1000 full batches, the Strand B curriculum / eval interval
  log_every_tokens: int = 1_000_000
  eval_every_tokens: int = 0  # 0: only the final eval
  eval_n: int = 512
  eval_ks: list[int] = field(default_factory=list)
  eval_groups: list[str] = field(default_factory=list)
  probe: dict = field(default_factory=dict)
  seed: int = 0
  run_name: str = ""
  amp: str = "none"
  compile: str = "auto"
  ckpt_every_s: float = 900.0
  max_time_s: float = 0.0
  micro_batch_tokens: int = 0
  save_model: bool = True
  save_dtype: str = "fp32"
  init_from: str = ""
  k_from_parent: bool = False  # start each group's curriculum at the k_cur its init_from parent reached
  stop_on_plateau: bool = False  # end the run once every group is complete or on its final plateau
  reset_drops_on_advance: bool = False  # any group's stage advance restores the full LR (single-group protocol)

  def __post_init__(self) -> None:
    if self.arm in S1:
      spec = S1[self.arm]
      self.groups = list(spec["groups"])
      self.group_weights = dict(spec["weights"])
      self.token_budget = spec["budget"]
      self.eval_at_tokens = list(spec.get("eval_at", []))
      self.k_cap = 192
      self.fmt, self.tagged, self.demos, self.route = "direct", True, 0, {}
      self.eval_groups = list(self.groups)
    elif self.arm in S2:
      spec = S2[self.arm]
      self.groups = list(GROUPS4)
      self.group_weights = dict(BLEND_W)
      self.token_budget = 500_000_000
      self.k_cap = 128
      self.fmt, self.tagged, self.demos = spec["fmt"], spec["tagged"], spec["demos"]
      self.route = dict(spec.get("route", {}))
      self.eval_groups = list(spec["eval_groups"])
    elif self.arm in XFER_INIT:
      parent = XFER_INIT[self.arm]
      self.groups, self.group_weights = ["A5"], {"A5": 1.0}
      self.token_budget = XFER_TOKENS
      self.k_cap = 192
      self.fmt, self.tagged, self.demos, self.route = "direct", True, 0, {}
      # A5 is the result; the other group of the parent measures forgetting
      self.eval_groups = ["A5"] + [g for g in S1[parent]["groups"] if g != "A5"]
      self.init_from = f"strand_b/blend/{_cell_name(1, parent, self.n_layers, self.d_model, self.n_heads, self.head_dim, 192, self.seed)}/model.pt"
      self.k_from_parent = True
    elif self.arm in S3_INIT:
      self.groups = ["S5"]
      self.group_weights = {"S5": 1.0}
      self.token_budget = 400_000_000
      self.k_cap = 128
      self.fmt, self.tagged, self.demos, self.route = "direct", True, 0, {}
      self.eval_groups = ["S5", "A5", "Z60"]
      self.probe = self.probe or {"group": "S5", "ks": [4, 8, 12, 16, 24, 32, 48, 64],
                                  "n": 256, "every_tokens": 5_000_000}
      parent = S3_INIT[self.arm]
      if parent:
        self.init_from = f"strand_b/blend/{_cell_name(1, parent, self.n_layers, self.d_model, self.n_heads, self.head_dim, 192, self.seed)}/model.pt"
    if not self.arm and self.eval_groups == list(GROUPS4) and self.groups != list(GROUPS4):
      # stage-0 custom cells: eval exactly the groups the cell trained on
      self.eval_groups = list(self.groups)
    if not self.eval_groups:
      self.eval_groups = list(self.groups)
    if not self.eval_ks:
      self.eval_ks = eval_grid(self.k_cap)

  def name(self) -> str:
    if self.run_name:
      return self.run_name
    label = self.arm or f"{'+'.join(self.groups)}_{self.fmt}_{'tag' if self.tagged else 'notag'}_d{self.demos}"
    return _cell_name(self.stage, label, self.n_layers, self.d_model, self.n_heads, self.head_dim, self.k_cap, self.seed)

  def task(self) -> BlendTask:
    return BlendTask(groups=list(self.groups), fmt=self.fmt, tagged=self.tagged, demos=self.demos,
                     route=dict(self.route), k_cap=self.k_cap, group_weights=dict(self.group_weights))


class Curriculum:
  def __init__(self, groups, k_cap, k_start, threshold, growth, patience_tokens, lr_drops):
    self.groups = list(groups)
    self.k_cap = k_cap
    self.k = {g: min(k_start, k_cap) for g in groups}
    self.threshold = threshold
    self.growth = growth
    self.patience_tokens = patience_tokens
    self.lr_drops = lr_drops
    self.drops = 0
    self.advance_tokens = {g: 0 for g in groups}
    self.status = {g: "advancing" for g in groups}
    self.completed_tokens = {g: None for g in groups}

  def all_complete(self) -> bool:
    return all(s == "complete" for s in self.status.values())

  def check(self, accs: dict[str, float], tokens: int) -> tuple[bool, bool]:
    advanced = False
    for g in self.groups:
      if self.status[g] in ("complete", "plateau"):
        continue
      if accs.get(g, 0.0) >= self.threshold:
        advanced = True
        self.advance_tokens[g] = tokens
        if self.k[g] >= self.k_cap:  # passed at the cap, not merely reached it
          self.status[g] = "complete"
          self.completed_tokens[g] = tokens
        else:
          self.k[g] = min(self.k_cap, int(math.ceil(self.k[g] * self.growth)))
    drop = False
    if not advanced and self.patience_tokens > 0:
      stalled = [g for g in self.groups if self.status[g] == "advancing"
                 and tokens - self.advance_tokens[g] >= self.patience_tokens]
      if stalled and self.drops < self.lr_drops:
        drop = True
        self.drops += 1
        for g in self.groups:
          self.advance_tokens[g] = tokens
      elif stalled:
        for g in stalled:
          self.status[g] = "plateau"
    return advanced, drop

  def state(self) -> dict:
    return {"k": self.k, "drops": self.drops, "advance_tokens": self.advance_tokens,
            "status": self.status, "completed_tokens": self.completed_tokens}

  def load(self, st: dict) -> None:
    self.k = {g: int(st["k"][g]) for g in self.groups}
    self.drops = int(st.get("drops", 0))
    self.advance_tokens = {g: int(st["advance_tokens"][g]) for g in self.groups}
    self.status = dict(st["status"])
    self.completed_tokens = st.get("completed_tokens", {g: None for g in self.groups})


def _lr(cfg: BlendConfig, step: int, drops: int) -> float:
  if cfg.warmup and step < cfg.warmup:
    return cfg.lr * (step + 1) / cfg.warmup
  return cfg.lr * (0.2 ** drops)


def train(cfg: BlendConfig, device=None, out_dir: Path | None = None) -> dict:
  global STOP
  STOP = False
  signal.signal(signal.SIGTERM, _sigterm)
  signal.signal(signal.SIGINT, _sigterm)
  seed_everything(cfg.seed)
  device = torch.device(device) if device is not None else get_device()
  try:
    amp = runtime.resolve_amp(cfg.amp, device)
  except ValueError:
    amp = None
  runtime.configure(device, amp)

  task = cfg.task()
  model_cfg = ModelConfig(
    vocab_size=VOCAB, n_layers=cfg.n_layers, d_model=cfg.d_model, n_heads=cfg.n_heads,
    head_dim=cfg.head_dim, d_ff_mult=cfg.d_ff_mult, max_len=3 * cfg.k_cap + 32,
    pos=cfg.pos,  # ty:ignore
  )
  model = Transformer(model_cfg)
  if cfg.init_from:
    src = RUNS_DIR / cfg.init_from
    if not src.exists() or (cfg.k_from_parent and not src.with_name("final.json").exists()):
      raise MissingParent(f"init_from missing or unfinished: {src}")
    model.load_state_dict(torch.load(src, map_location="cpu", weights_only=False)["state_dict"])
  model = model.to(device)
  opt = runtime.make_optimizer(model.parameters(), cfg.lr, cfg.weight_decay, device)
  loss_fn = runtime.maybe_compile(model.loss, runtime.resolve_flag(cfg.compile, device))

  out_dir = out_dir or RUNS_DIR / "strand_b" / "blend" / cfg.name()
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "params": model.num_params()}, indent=2))
  ckpt = runtime.Checkpointer(out_dir, cfg.ckpt_every_s)
  # CPU: same data stream on every machine; a continuation must not replay its parent's stream
  data_rng = torch.Generator().manual_seed(cfg.seed * 1000 + 7 + (500 if cfg.k_from_parent else 0))
  cur = Curriculum(cfg.groups, cfg.k_cap, cfg.k_start, cfg.curriculum_threshold, cfg.curriculum_growth,
                   cfg.patience_tokens, cfg.lr_drops)
  if cfg.k_from_parent:
    parent_k = json.loads((RUNS_DIR / cfg.init_from).with_name("final.json").read_text())["k_cur_final"]
    cur.k = {g: min(int(parent_k[g]), cfg.k_cap) for g in cfg.groups}
  step, tokens, elapsed0, stop_reason = 0, 0, 0.0, "budget"
  # `tokens` counts batch positions including padding, as in train/trainer.py; tokens_real leaves padding out
  tokens_real, group_tokens = 0, {g: 0 for g in cfg.groups}
  state = ckpt.load(device)
  if state is not None:
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    runtime.set_rng_state(state["rng"])
    data_rng.set_state(state["data_rng"].cpu())
    cur.load(state["curriculum"])
    step, tokens, elapsed0 = state["step"], state["tokens"], state["elapsed"]
    tokens_real, group_tokens = state["tokens_real"], state["group_tokens"]
    print(json.dumps({"resumed": str(out_dir), "step": step, "tokens": tokens}), flush=True)
  log = runtime.open_log(out_dir / "metrics.jsonl", step if state is not None else None)

  t0 = time.perf_counter() - elapsed0
  next_check, next_log, next_probe = tokens + cfg.check_every_tokens, tokens, tokens
  hist = [h for h in sorted(cfg.eval_at_tokens) if h > tokens]
  hist_done = 0
  evals_log = (out_dir / "evals.jsonl").open("a")

  def save_ckpt() -> None:
    ckpt.save({"model": model.state_dict(), "opt": opt.state_dict(),
               "rng": runtime.rng_state(), "data_rng": data_rng.get_state(),
               "step": step, "tokens": tokens, "tokens_real": tokens_real, "group_tokens": group_tokens,
               "curriculum": cur.state(), "elapsed": time.perf_counter() - t0})

  last_loss = None
  try:
    while tokens < cfg.token_budget:
      if STOP:
        # interrupted, not finished: keep the checkpoint and write no final.json, so a re-run resumes
        save_ckpt()
        raise SystemExit(130)
      if cfg.max_time_s and time.perf_counter() - t0 >= cfg.max_time_s:
        stop_reason = "time"
        break
      lr = _lr(cfg, step, cur.drops)
      for g in opt.param_groups:
        g["lr"] = lr
      losses = []
      for g, w, batch in sample_train_batches(task, cur.k, rng=data_rng, token_budget=cfg.batch_tokens):
        tokens += batch.ids.numel()
        tokens_real += int(batch.lengths.sum())
        group_tokens[g] += batch.ids.numel()
        chunks = runtime.micro_batches(batch.ids, batch.labels, cfg.micro_batch_tokens)
        for ids, labels in chunks:
          with runtime.amp_ctx(device, amp):
            loss = loss_fn(ids.to(device), labels.to(device)) * (w / len(chunks))
          loss.backward()
          losses.append(loss.detach())
      torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
      opt.step()
      opt.zero_grad(set_to_none=True)
      step += 1
      if tokens >= next_log:
        last_loss = float(torch.stack(losses).sum())
        row = {"step": step, "loss": last_loss, "lr": round(lr, 8), "tokens": tokens,
               "tokens_real": tokens_real, "group_tokens": dict(group_tokens),
               "k_cur": dict(cur.k), "elapsed_s": round(time.perf_counter() - t0, 1)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
        next_log = tokens + cfg.log_every_tokens
      if tokens >= next_check:
        accs = {}
        for g in cfg.groups:
          if cur.status[g] == "complete":
            accs[g] = 1.0
          else:
            # greedy, as in Strand B; under the oracle route, so a routing error does not hold back execution
            accs[g] = blend_eval.accuracy_greedy(model, task, g, cur.k[g], n=cfg.eval_n, device=device,
                                                 seed=1234 + 97 * step + ALL_GROUPS.index(g),
                                                 route="oracle", amp=amp)["acc"]
        advanced, drop = cur.check(accs, tokens)
        if advanced and cfg.reset_drops_on_advance:  # as trainer.py: an advance restores the full LR
          cur.drops = 0
        log.write(json.dumps({"step": step, "event": "check", "tokens": tokens, "acc": accs,
                              "k_cur": dict(cur.k), "status": dict(cur.status),
                              "advanced": advanced, "drop": drop}) + "\n")
        log.flush()
        model.train()
        next_check = tokens + cfg.check_every_tokens
      if hist_done < len(hist) and tokens >= hist[hist_done]:
        if hist[hist_done] < cfg.token_budget:
          ev = blend_eval.evaluate(model, task, cfg.eval_groups, cfg.eval_ks, n=cfg.eval_n,
                                   device=device, seed=999_999 + hist_done, amp=amp)
          evals_log.write(json.dumps({"step": step, "tokens": tokens, "groups": ev["groups"]}) + "\n")
          evals_log.flush()
          model.train()
        hist_done += 1
      if cfg.probe and tokens >= next_probe:
        rows = []
        for k in cfg.probe.get("ks", [8, 16, 24, 32, 48]):
          rows.append({"k": int(k), **blend_eval.accuracy_tf(model, task, cfg.probe["group"], int(k),
                                                             n=int(cfg.probe.get("n", 256)), device=device,
                                                             seed=31337 + 7 * int(k), amp=amp)})
        log.write(json.dumps({"step": step, "event": "probe", "tokens": tokens,
                              "group": cfg.probe["group"], "rows": rows}) + "\n")
        log.flush()
        model.train()
        next_probe = tokens + int(cfg.probe.get("every_tokens", 5_000_000))
      if ckpt.due():
        save_ckpt()
      if cur.all_complete():
        stop_reason = "complete"
        break
      if cfg.stop_on_plateau and all(st in ("complete", "plateau") for st in cur.status.values()):
        stop_reason = "plateau"
        break
    if stop_reason == "budget" and tokens >= cfg.token_budget:
      stop_reason = "tokens"
    if cur.all_complete() and stop_reason in ("tokens", "budget"):
      stop_reason = "complete"
  finally:
    pass

  model.eval()
  result = blend_eval.evaluate(model, task, cfg.eval_groups, cfg.eval_ks, n=cfg.eval_n, device=device,
                               seed=999_999, amp=amp)
  groups = result["groups"]
  primary = cfg.eval_groups[0]
  final = {
    "name": cfg.name(),
    "params": model.num_params(),
    "tokens": tokens,
    "tokens_real": tokens_real,
    "group_tokens": group_tokens,
    "steps_run": step,
    "train_s": round(time.perf_counter() - t0, 1),
    "stop_reason": stop_reason,
    "k_cur_final": dict(cur.k),
    "group_status": dict(cur.status),
    "k_star": min(v["k_star"] for v in groups.values()),
    "k_star_tf": min(v["k_star_tf"] for v in groups.values()),
    "acc": groups[primary]["curve"],
    "groups": groups,
    **({"ambiguous": result["ambiguous"]} if "ambiguous" in result else {}),
    "eval_groups": list(cfg.eval_groups),
    "threshold": 0.9,
    "seed": cfg.seed,
    "lr": cfg.lr,
  }
  if cfg.save_model:
    save_model(model, model_cfg, out_dir / "model.pt", cfg.save_dtype)
  (out_dir / "final.json").write_text(json.dumps(final, indent=2))
  ckpt.clear()
  log.close()
  evals_log.close()
  return final
