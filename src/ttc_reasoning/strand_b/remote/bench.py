"""30-minute benchmark for the large GPU: throughput, memory and a short convergence probe, then a cost
projection per Tier P/M cell (strand_b_proposal.md section 11.2).

Phase 1 (~12 min): per model, steady-state training throughput (tokens/s, step time, peak memory) on A5
  direct (k = 64) and CoT (k = 128), bf16 + compile, plus one KV-cached CoT evaluation pass.
Phase 2 (rest): Qwen3-0.6B, A5 direct, normal curriculum, wall-clock capped, to see how fast k_cur grows.

  python -m ttc_reasoning.strand_b.remote.bench --minutes 30          # price and peak looked up by GPU name

Run it on each candidate card (RTX PRO 6000 and H100 SXM) and pick by projected $ per cell, not by $/h.
"""

import argparse
import json
import time

import numpy as np
import torch

from ttc_reasoning.common.device import get_device
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.eval.kstar import accuracy_at_k
from ttc_reasoning.strand_b.models.pretrained import PretrainedLM
from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer
from ttc_reasoning.strand_b.tasks.groups import get_group
from ttc_reasoning.strand_b.tasks.word_problem import Vocab, sample_batch_fast
from ttc_reasoning.strand_b.train import runtime, trainer

PANEL = ["HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen3-0.6B-Base", "unsloth/Llama-3.2-1B", "Qwen/Qwen3-1.7B-Base"]
TIER_M = {"L32_d384": (32, 384, 6), "L12_d640": (12, 640, 10)}


def throughput(model, group, fmt, k, tokens, micro, device, steps=12, warm=4) -> dict:
  amp = torch.bfloat16
  opt = runtime.make_optimizer(model.parameters(), 1e-5, 0.0, device)
  loss_fn = runtime.maybe_compile(model.loss, True)
  rng = np.random.default_rng(0)
  bs = max(8, tokens // trainer.seq_len(fmt, k))
  torch.cuda.reset_peak_memory_stats()
  times = []
  for i in range(warm + steps):
    b = runtime.to_device(sample_batch_fast(group, fmt, bs, k, k, rng), device)
    torch.cuda.synchronize()
    t = time.perf_counter()
    chunks = runtime.micro_batches(b["input_ids"], b["labels"], micro)
    for ids, lab in chunks:
      with runtime.amp_ctx(device, amp):
        loss = loss_fn(ids, lab) / len(chunks)
      loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    if i >= warm:
      times.append(time.perf_counter() - t)
  step_s = float(np.median(times))
  ntok = bs * trainer.seq_len(fmt, k)
  return {
    "fmt": fmt,
    "k": k,
    "tokens_per_step": ntok,
    "step_s": round(step_s, 4),
    "tokens_per_s": round(ntok / step_s),
    "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
  }


def eval_time(model, group, device) -> float:
  t = time.perf_counter()
  with runtime.amp_ctx(device, torch.bfloat16):
    accuracy_at_k(model, group, "cot", 128, 512, np.random.default_rng(0), device)
  torch.cuda.synchronize()
  return round(time.perf_counter() - t, 1)


# substring of torch.cuda.get_device_name() -> (RunPod $/h, Nov 2026; dense bf16 tensor TFLOP/s, fp32 accumulate)
# Peaks are vendor dense figures; the RTX PRO 6000 Blackwell value is an estimate. Override with flags.
GPUS = {
  "PRO 6000": (2.69, 500),
  "H100": (4.39, 989),
  "H200": (5.29, 989),
  "B200": (8.99, 2250),
  "A100": (2.19, 312),
  "L40S": (1.09, 362),
  "RTX 6000 Ada": (1.09, 364),
  "5090": (1.39, 210),
  "4090": (0.89, 165),
}


def gpu_spec(name: str) -> tuple[float, float]:
  for key, spec in GPUS.items():
    if key in name:
      return spec
  return (0.0, 0.0)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--minutes", type=float, default=30)
  ap.add_argument("--usd-per-hour", type=float, default=0.0, help="0: look up by GPU name")
  ap.add_argument("--peak-tflops", type=float, default=0.0, help="0: look up by GPU name (for MFU)")
  ap.add_argument("--assumed-tokens", type=float, default=0.3e9, help="tokens per Tier P cell (max_tokens in p_*.yaml)")
  ap.add_argument("--micro-batch-tokens", type=int, default=16384)
  args = ap.parse_args()
  device = get_device()
  assert device.type == "cuda", "the benchmark is for the CUDA pod"
  runtime.configure(device, torch.bfloat16)
  t_end = time.monotonic() + 60 * args.minutes
  group = get_group("A5")
  vocab = Vocab(group.order)
  usd, peak = gpu_spec(torch.cuda.get_device_name())
  usd, peak = args.usd_per_hour or usd, (args.peak_tflops or peak) * 1e12
  out = {"gpu": torch.cuda.get_device_name(), "usd_per_hour": usd, "peak_tflops": peak / 1e12, "models": {}}
  path = RUNS_DIR / "bench" / f"remote_bench_{int(time.time())}.json"
  path.parent.mkdir(parents=True, exist_ok=True)

  def dump():
    path.write_text(json.dumps(out, indent=2))

  for name in PANEL + list(TIER_M):
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    if name in TIER_M:
      L, d, h = TIER_M[name]
      model = Transformer(ModelConfig(vocab_size=vocab.size, n_layers=L, d_model=d, n_heads=h, max_len=1100)).to(device)
    else:
      model = PretrainedLM(name, vocab.size).to(device)
    n = model.num_params()
    rows = [
      throughput(model, group, "direct", 64, 16384, args.micro_batch_tokens, device),
      throughput(model, group, "cot", 128, 16384, args.micro_batch_tokens, device),
    ]
    r = {
      "params": n,
      "throughput": rows,
      "cot_eval_k128_n512_s": eval_time(model, group, device),
      "load_and_bench_s": round(time.perf_counter() - t0, 1),
    }
    tps = rows[0]["tokens_per_s"]
    r["mfu_direct"] = round(6 * n * tps / peak, 3) if peak else None
    r["projected_cell_h"] = round(args.assumed_tokens / tps / 3600, 2)
    r["projected_cell_usd"] = round(r["projected_cell_h"] * usd, 2)
    out["models"][name] = r
    print(json.dumps({name: r}), flush=True)
    dump()
    del model
    if time.monotonic() > t_end - 8 * 60:
      out["note"] = "phase 1 cut short to leave time for the convergence probe"
      break

  remaining = t_end - time.monotonic() - 60
  if remaining > 120:
    cfg = trainer.TrainConfig(
      group="A5",
      fmt="direct",
      pretrained="Qwen/Qwen3-0.6B-Base",
      k_train_max=128,
      lr=1e-4,
      amp="bf16",
      tokens_per_batch=16384,
      micro_batch_tokens=args.micro_batch_tokens,
      eval_every=200,
      steps=10**6,
      max_time_s=remaining,
      ckpt_every_s=0,
      run_name="bench_probe_qwen3_0.6b",
      eval_ks=[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128],
    )
    final = trainer.train(cfg, device=device, out_dir=RUNS_DIR / "bench" / cfg.run_name)
    out["probe"] = {k: final[k] for k in ("k_star", "k_cur_final", "steps_run", "train_s", "stop_reason")}
    out["probe"]["tokens_seen"] = final["tokens"]
  dump()
  print(json.dumps(out, indent=2))
  print(f"wrote {path}")


if __name__ == "__main__":
  main()
