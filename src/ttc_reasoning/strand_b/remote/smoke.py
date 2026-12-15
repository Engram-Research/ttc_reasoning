"""Pod smoke tests (scripts/remote/smoke_small.sh, smoke_large.sh). Each check prints PASS/FAIL; the
process exits non-zero if any check failed. Outputs go to runs/strand_b/smoke_* and are deleted first.

  python -m ttc_reasoning.strand_b.remote.smoke small   # 4090: Tier X path, new groups, resume, locks
  python -m ttc_reasoning.strand_b.remote.smoke large   # H100: Tier P path (Qwen3-0.6B), resume, D-int, stitch
"""

import json
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
import yaml

from ttc_reasoning.common.device import get_device
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.train.dint import DIntConfig
from ttc_reasoning.strand_b.train.dint import train as dint_train
from ttc_reasoning.strand_b.train.trainer import TrainConfig, train

QWEN = "Qwen/Qwen3-0.6B-Base"
TINY = dict(
  n_layers=2,
  d_model=64,
  n_heads=2,
  k_train_max=8,
  steps=60,
  tokens_per_batch=2048,
  eval_every=20,
  eval_n=64,
  eval_ks=[1, 2, 4, 8],
)
P_TINY = dict(
  pretrained=QWEN,
  amp="bf16",
  lr=1e-4,
  k_train_max=8,
  steps=20,
  tokens_per_batch=4096,
  micro_batch_tokens=2048,
  warmup=5,
  eval_every=10,
  eval_n=32,
  eval_ks=[1, 2, 4, 8],
)
results: list[tuple[str, bool, str]] = []


def check(name):
  def wrap(fn):
    t = time.time()
    try:
      msg = fn() or ""
      results.append((name, True, msg))
      print(f"PASS {name} ({time.time() - t:.0f}s) {msg}", flush=True)
    except Exception:
      results.append((name, False, traceback.format_exc()))
      print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    return fn

  return wrap


def grid_proc(spec: dict, tmp: Path, tag: str) -> subprocess.Popen:
  path = tmp / f"{tag}.yaml"
  path.write_text(yaml.safe_dump(spec))
  log = open(tmp / f"{tag}.log", "w")
  return subprocess.Popen(
    [sys.executable, "-m", "ttc_reasoning.strand_b.train.grid", str(path)], stdout=log, stderr=subprocess.STDOUT
  )


def kill_resume(spec: dict, exp_root: Path, tmp: Path, timeout: float = 900) -> str:
  """Start a cell, SIGKILL it once a checkpoint exists, then rerun it to a few steps past the checkpoint."""
  p = grid_proc(spec, tmp, "resume_a")
  t = time.time()
  ckpts = []
  while not ckpts:
    if p.poll() is not None:
      raise RuntimeError(f"cell exited before checkpointing: {(tmp / 'resume_a.log').read_text()[-2000:]}")
    if time.time() - t > timeout:
      p.kill()
      raise TimeoutError("no checkpoint written")
    time.sleep(1)
    ckpts = list(exp_root.glob("*/ckpt.pt"))
  time.sleep(0.5)
  p.send_signal(signal.SIGKILL)
  p.wait()
  for lock in exp_root.glob("*/.lock"):  # what run_queue.sh does on restart
    lock.unlink()
  step = torch.load(ckpts[0], map_location="cpu", weights_only=False)["step"]
  spec = {**spec, "base": {**spec["base"], "steps": step + 2 * spec["base"]["eval_every"]}}
  q = grid_proc(spec, tmp, "resume_b")
  if q.wait() != 0:
    raise RuntimeError((tmp / "resume_b.log").read_text()[-2000:])
  log = (tmp / "resume_b.log").read_text()
  assert '"resumed"' in log, "rerun did not resume from the checkpoint"
  cell = ckpts[0].parent
  assert (cell / "final.json").exists() and not (cell / "ckpt.pt").exists()
  rows = [json.loads(r)["step"] for r in (cell / "metrics.jsonl").read_text().splitlines()]
  assert rows == sorted(rows) and len(set(rows)) == len(rows), f"metrics steps not monotone: {rows}"
  return f"killed at step {step}, resumed to {rows[-1]}"


def small(tmp: Path) -> None:
  root = RUNS_DIR / "strand_b"
  device = get_device()

  @check("cuda present")
  def _():
    assert device.type == "cuda", device
    return torch.cuda.get_device_name()

  for g in ("S4", "PSL27"):
    for fmt in ("direct", "cot"):

      @check(f"tiny {g} {fmt} (fp32, compile, fast sampler)")
      def _(g=g, fmt=fmt):
        f = train(TrainConfig(group=g, fmt=fmt, **TINY), device=device, out_dir=tmp / f"{g}_{fmt}")
        return f"k*={f['k_star']} {f['train_s']}s"

  @check("bf16 autocast cell")
  def _():
    f = train(TrainConfig(group="A5", fmt="direct", amp="bf16", **TINY), device=device, out_dir=tmp / "bf16")
    return f"k*={f['k_star']}"

  @check("fp32 keeps TF32 off")
  def _():
    train(TrainConfig(group="A5", fmt="direct", **{**TINY, "steps": 2}), device=device, out_dir=tmp / "tf32")
    assert not torch.backends.cuda.matmul.allow_tf32

  @check("kill + resume")
  def _():
    exp = "smoke_small_resume"
    shutil.rmtree(root / exp, ignore_errors=True)
    spec = {
      "experiment": exp,
      "base": {
        "group": "PSL27",
        "fmt": "direct",
        **TINY,
        "steps": 100000,
        "k_train_max": 64,
        "eval_ks": [1, 2, 4, 8, 16, 32, 64],
        "ckpt_every_s": 2.0,
      },
    }
    return kill_resume(spec, root / exp, tmp)

  @check("parallel workers claim each cell once")
  def _():
    exp = "smoke_small_locks"
    shutil.rmtree(root / exp, ignore_errors=True)
    spec = {"experiment": exp, "base": {"group": "S4", "fmt": "direct", **TINY}, "grid": {"seed": [0, 1, 2, 3, 4, 5]}}
    ps = [grid_proc(spec, tmp, f"lock{i}") for i in range(3)]
    assert all(p.wait() == 0 for p in ps)
    started = sum(open(tmp / f"lock{i}.log").read().count("] S4_direct") for i in range(3))
    done = len(list((root / exp).glob("*/final.json")))
    assert started == 6 and done == 6, (started, done)
    return "6 cells, 3 workers, no duplicates"

  @check("pytest tests/strand_b")
  def _():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/strand_b"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    return r.stdout.strip().splitlines()[-1]


def large(tmp: Path) -> None:
  from ttc_reasoning.strand_b.eval.stitch import schedule
  from ttc_reasoning.strand_b.models.pretrained import PretrainedLM, load_model
  from ttc_reasoning.strand_b.tasks.groups import get_group
  from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k
  import numpy as np

  root = RUNS_DIR / "strand_b"
  device = get_device()
  exp = "smoke_large"
  shutil.rmtree(root / exp, ignore_errors=True)

  @check("cuda present")
  def _():
    assert device.type == "cuda", device
    free, total = torch.cuda.mem_get_info()
    return f"{torch.cuda.get_device_name()} {total / 2**30:.0f} GB"

  @check("Qwen3-0.6B direct: bf16 + compile + micro-batches, bf16 save, reload")
  def _():
    cfg = TrainConfig(group="A5", fmt="direct", save_dtype="bf16", **P_TINY)
    f = train(cfg, device=device, out_dir=root / exp / cfg.name())
    m = load_model(root / exp / cfg.name() / "model.pt", device)
    assert isinstance(m, PretrainedLM)
    return f"k*={f['k_star']} {f['train_s']}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"

  @check("Qwen3-0.6B CoT (fp32 save, KV-cached greedy eval)")
  def _():
    cfg = TrainConfig(group="A5", fmt="cot", **P_TINY)
    f = train(cfg, device=device, out_dir=root / exp / cfg.name())
    return f"k*={f['k_star']} step_p={f.get('step_p')}"

  @check("KV-cached greedy == uncached greedy")
  def _():
    cfg = TrainConfig(group="A5", fmt="cot", **P_TINY)
    m = load_model(root / exp / cfg.name() / "model.pt", device).eval()
    ids = torch.randint(0, 60, (4, 10), device=device)
    a = m.greedy_extend(ids, 12, 60)
    m.stitched = True  # forces the uncached path
    b = m.greedy_extend(ids, 12, 60)
    m.stitched = False
    agree = (a == b).float().mean().item()
    assert agree > 0.95, agree  # fp32: should be exact; allow rare argmax ties
    return f"agreement {agree:.3f}"

  @check("D-int from the CoT parent (pretrained, bf16)")
  def _():
    d = DIntConfig(
      group="A5",
      pretrained=QWEN,
      parent_experiment=exp,
      parent_fmt="cot",
      amp="bf16",
      lr=1e-4,
      k_train_max=8,
      steps=20,
      tokens_per_batch=4096,
      micro_batch_tokens=2048,
      warmup=5,
      eval_every=10,
      eval_n=32,
      eval_ks=[1, 2, 4, 8],
    )
    f = dint_train(d, device=device, out_dir=root / exp / ("dint_" + d.name()))
    return f"k*={f['k_star']}"

  @check("stitch schedule on the D cell")
  def _():
    cfg = TrainConfig(group="A5", fmt="direct", save_dtype="bf16", **P_TINY)
    m = load_model(root / exp / cfg.name() / "model.pt", device)
    s = schedule(m.n_layers, 10, 13, 2)
    m.set_layer_schedule(s)
    assert len(m.body.layers) == m.n_layers + 4
    acc = accuracy_at_k(m, get_group("A5"), "direct", 4, 64, np.random.default_rng(0), device)
    m.set_layer_schedule(list(range(m.n_layers)))
    return f"{len(s)} layers, acc@4={acc:.2f}"

  @check("random-init build (Llama-3.2-1B config)")
  def _():
    m = PretrainedLM("unsloth/Llama-3.2-1B", 64, init="random").to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
      out = m(torch.randint(0, 64, (2, 16), device=device))
    assert out.shape == (2, 16, 64)
    return f"{m.num_params() / 1e9:.2f}B params"

  @check("Tier P kill + resume")
  def _():
    rexp = "smoke_large_resume"
    shutil.rmtree(root / rexp, ignore_errors=True)
    base = {k: v for k, v in P_TINY.items()}
    base.update(
      group="A5",
      fmt="direct",
      steps=100000,
      k_train_max=64,
      eval_ks=[1, 2, 4, 8, 16, 32, 64],
      ckpt_every_s=20.0,
      save_model=False,
    )
    return kill_resume({"experiment": rexp, "base": base}, root / rexp, tmp)

  @check("Tier M shape builds and steps (L32 d384, bf16)")
  def _():
    cfg = TrainConfig(
      group="A5", fmt="direct", amp="bf16", **{**TINY, "n_layers": 32, "d_model": 384, "n_heads": 6, "steps": 20}
    )
    f = train(cfg, device=device, out_dir=tmp / "tier_m")
    return f"{f['params'] / 1e6:.0f}M params"


def main() -> None:
  mode = sys.argv[1] if len(sys.argv) > 1 else "small"
  with tempfile.TemporaryDirectory() as d:
    {"small": small, "large": large}[mode](Path(d))
  n_fail = sum(not ok for _, ok, _ in results)
  print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
  raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
  main()
