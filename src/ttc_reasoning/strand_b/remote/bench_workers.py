"""Aggregate training throughput against the number of concurrent workers (A5 L8 d128 cot_echo, fp32, 16384 tokens).

  python -m ttc_reasoning.strand_b.remote.bench_workers 4 6 8
Run it on an idle GPU. Each worker trains a throwaway model in a temporary directory; nothing is written to runs/.
The first 500 steps (compilation, start-up) are excluded.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def one(out: Path, steps: int, every: int) -> None:
  from ttc_reasoning.strand_b.train.trainer import TrainConfig, train

  cfg = TrainConfig(group="A5", fmt="cot_echo", n_layers=8, d_model=128, n_heads=2, k_train_max=32, curriculum=False,
                    steps=steps, tokens_per_batch=16384, eval_every=every, eval_n=8, eval_ks=[1], monitor=False,
                    ckpt_every_s=0, save_model=False)
  train(cfg, out_dir=out)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("workers", type=int, nargs="*", default=[4, 6, 8])
  ap.add_argument("--steps", type=int, default=1500)
  ap.add_argument("--every", type=int, default=500)
  ap.add_argument("--one", default="")
  args = ap.parse_args()
  if args.one:
    return one(Path(args.one), args.steps, args.every)
  for n in args.workers:
    with tempfile.TemporaryDirectory() as tmp:
      cmd = [sys.executable, "-m", "ttc_reasoning.strand_b.remote.bench_workers", "--steps", str(args.steps), "--every", str(args.every)]
      procs = [subprocess.Popen([*cmd, "--one", f"{tmp}/{i}"], stdout=subprocess.DEVNULL) for i in range(n)]
      if any([p.wait() for p in procs]):
        raise SystemExit(f"a worker failed at {n} workers (out of memory?)")
      rates = []
      for i in range(n):
        rows = [json.loads(x) for x in Path(tmp, str(i), "metrics.jsonl").read_text().splitlines()]
        rates.append((rows[-1]["step"] - rows[0]["step"]) / (rows[-1]["elapsed_s"] - rows[0]["elapsed_s"]))
    print(f"{n} workers: {sum(rates):.1f} steps/s in total, {sum(rates) / n:.1f} per worker", flush=True)


if __name__ == "__main__":
  main()
