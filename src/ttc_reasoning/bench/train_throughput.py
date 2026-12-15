"""Phase 0: training throughput of Tier X models on this machine.

Measures forward + backward + AdamW step tokens/s for a grid of model sizes and sequence lengths.

> python -m ttc_reasoning.bench.train_throughput --layers 2 6 12 --d-model 256 512 --seq-len 256 1024

## numbers obtained 2026Nov18
> .venv/bin/python -m ttc_reasoning.bench.train_throughput
device=mps torch=2.15.0 -> /Users/md1/Desktop/ttc_reasoning/runs/bench/train_throughput_mps_fp32.jsonl
{"n_layers": 2, "d_model": 128, "params_m": 0.43, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 605941, "approx_tflops": 1.55}
{"n_layers": 2, "d_model": 128, "params_m": 0.43, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 355112, "approx_tflops": 0.91}
{"n_layers": 2, "d_model": 256, "params_m": 1.64, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 239821, "approx_tflops": 2.36}
{"n_layers": 2, "d_model": 256, "params_m": 1.64, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 153753, "approx_tflops": 1.51}
{"n_layers": 2, "d_model": 512, "params_m": 6.43, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 89583, "approx_tflops": 3.45}
{"n_layers": 2, "d_model": 512, "params_m": 6.43, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 62853, "approx_tflops": 2.42}
{"n_layers": 6, "d_model": 128, "params_m": 1.22, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 207707, "approx_tflops": 1.52}
{"n_layers": 6, "d_model": 128, "params_m": 1.22, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 119806, "approx_tflops": 0.87}
{"n_layers": 6, "d_model": 256, "params_m": 4.79, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 81559, "approx_tflops": 2.34}
{"n_layers": 6, "d_model": 256, "params_m": 4.79, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 51910, "approx_tflops": 1.49}
{"n_layers": 6, "d_model": 512, "params_m": 19.02, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 30040, "approx_tflops": 3.43}
{"n_layers": 6, "d_model": 512, "params_m": 19.02, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 20929, "approx_tflops": 2.39}
{"n_layers": 12, "d_model": 128, "params_m": 2.4, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 102708, "approx_tflops": 1.48}
{"n_layers": 12, "d_model": 128, "params_m": 2.4, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 59834, "approx_tflops": 0.86}
{"n_layers": 12, "d_model": 256, "params_m": 9.52, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 40947, "approx_tflops": 2.34}
{"n_layers": 12, "d_model": 256, "params_m": 9.52, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 25647, "approx_tflops": 1.46}
{"n_layers": 12, "d_model": 512, "params_m": 37.91, "seq_len": 256, "batch": 128, "dtype": "fp32", "tokens_per_s": 14920, "approx_tflops": 3.39}
{"n_layers": 12, "d_model": 512, "params_m": 37.91, "seq_len": 1024, "batch": 32, "dtype": "fp32", "tokens_per_s": 10432, "approx_tflops": 2.37}

"""

import argparse
import itertools
import json
import time

import torch

from ttc_reasoning.common.device import get_device, seed_everything, sync
from ttc_reasoning.common.paths import RUNS_DIR
from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def bench_one(cfg: ModelConfig, batch: int, seq_len: int, steps: int, warmup: int, dtype: str, device) -> dict:
  model = Transformer(cfg).to(device)
  opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
  x = torch.randint(0, cfg.vocab_size, (batch, seq_len), device=device)
  use_autocast = dtype != "fp32"

  def step():
    with torch.autocast(device.type, dtype=DTYPES[dtype], enabled=use_autocast):
      loss = model.loss(x, x)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

  for _ in range(warmup):
    step()
  sync(device)
  t0 = time.perf_counter()
  for _ in range(steps):
    step()
  sync(device)
  dt = time.perf_counter() - t0
  tok_s = batch * seq_len * steps / dt
  n = model.num_params()
  return {
    "n_layers": cfg.n_layers,
    "d_model": cfg.d_model,
    "params_m": round(n / 1e6, 2),
    "seq_len": seq_len,
    "batch": batch,
    "dtype": dtype,
    "tokens_per_s": round(tok_s),
    # 6N FLOPs/token ignores attention; good enough for a lower bound
    "approx_tflops": round(6 * n * tok_s / 1e12, 2),
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--layers", type=int, nargs="+", default=[2, 6, 12])
  ap.add_argument("--d-model", type=int, nargs="+", default=[128, 256, 512])
  ap.add_argument("--seq-len", type=int, nargs="+", default=[256, 1024])
  ap.add_argument("--tokens-per-batch", type=int, default=32768)
  ap.add_argument("--steps", type=int, default=20)
  ap.add_argument("--warmup", type=int, default=3)
  ap.add_argument("--dtype", choices=list(DTYPES), default="fp32")
  ap.add_argument("--pos", choices=["rope", "nope"], default="rope")
  ap.add_argument("--device", default=None)
  args = ap.parse_args()

  seed_everything(0)
  device = get_device(args.device)
  out = RUNS_DIR / "bench" / f"train_throughput_{device.type}_{args.dtype}.jsonl"
  out.parent.mkdir(parents=True, exist_ok=True)
  print(f"device={device} torch={torch.__version__} -> {out}")
  with out.open("a") as f:
    for n_layers, d_model, seq_len in itertools.product(args.layers, args.d_model, args.seq_len):
      cfg = ModelConfig(
        vocab_size=128, n_layers=n_layers, d_model=d_model, n_heads=max(1, d_model // 64), max_len=seq_len
      )
      batch = max(1, args.tokens_per_batch // seq_len)
      row = bench_one(cfg, batch, seq_len, args.steps, args.warmup, args.dtype, device)
      print(json.dumps(row))
      f.write(json.dumps(row) + "\n")
      if device.type == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
  main()
