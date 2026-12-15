# Remote benchmark: RTX PRO 6000 Blackwell 96 GB (26 Nov 2026)

RunPod secure cloud, US-NC-3, $2.69/h, 16 vCPU, CUDA 13.2 host, torch 2.15, Python 3.14. 30-minute
`bench_large.sh` run. Raw outputs: `runs/bench/remote_bench_1795667235.json`, the probe cell
`runs/bench/bench_probe_qwen3_0.6b/`, log `runs/remote_logs/bench_pro6000/bench_run.log`.

The H100 SXM comparison was abandoned. The pod never finished setup (dropped connections, slow network
filesystem), and the decision was made to run everything on the PRO 6000. The numbers below therefore have
no H100 counterpart.

## Throughput

bf16 autocast, fp32 master weights, `torch.compile`, fused AdamW, 16k tokens per step (micro-batches of
16k). A5, direct at k = 64 and CoT at k = 128. MFU is against an *estimated* dense bf16 peak of
500 TFLOP/s. Llama-3.2-1B at 70% suggests the true peak is higher, so the MFU column is relative only.
Cell cost is at the 0.3B-token cap, training only.

| Model | Params | Direct tok/s | CoT tok/s | Peak mem | MFU | CoT eval (k=128, n=512) | 0.3B-token cell |
|---|---|---|---|---|---|---|---|
| SmolLM2-360M | 362M | 100.0k | 94.4k | 23 GB | 0.43 | 3.2 s | 0.83 h, $2.23 |
| Qwen3-0.6B-Base | 596M | 69.5k | 62.3k | 33 GB | 0.50 | 7.6 s | 1.20 h, $3.23 |
| Llama-3.2-1B | 1236M | 47.1k | 45.3k | 41 GB | 0.70 | 3.0 s | 1.77 h, $4.76 |
| Qwen3-1.7B-Base | 1721M | 30.5k | 28.8k | 63 GB | 0.63 | 8.2 s | 2.74 h, $7.37 |
| Tier M L32 d384 | 57M | 402k | 398k | 9 GB | 0.27 | 18.9 s | 0.21 h, $0.56 |
| Tier M L12 d640 | 59M | 472k | 486k | 6 GB | 0.34 | 15.8 s | 0.18 h, $0.48 |

- **Memory.** Every panel model fits with full AdamW and no gradient checkpointing; the largest peaks at 63 of 96 GB.
- **Compute is not the bottleneck at Tier M.** The 57–59M models sustain 0.4–0.5M tok/s. The deep-narrow
  shape is only ~15% slower than the shallow-wide one at matched parameters, so the B-C3 comparison is not
  confounded by large throughput differences.
- **CoT evaluation is cheap.** One KV-cached pass at k = 128 over 512 samples takes 3–8 s for the panel models.
  It is slower for Tier M (16–19 s), which uses the uncached path.

## Convergence probe (Qwen3-0.6B-Base, A5 direct, lr 1e-4, bf16)

This is the first Tier P data point, not a k\* measurement: the run stopped on the wall-clock limit while
still advancing.

- 4,400 steps, 72M tokens, 21 minutes. Effective 57.8k tok/s including evaluation (17% overhead over the
  raw 69.5k).
- The curriculum reached k_cur = 8. Final accuracy is 100% for k ≤ 4, 99.4% at 6, 92.8% at 8, and chance
  (1–3%) for k ≥ 12. **k\* = 8.**
- Progress came in steps: k\* = 2 by step 200, 3 by 800, 4 by 1,800, 6 by 2,800, 8 by 3,600. There was
  a long flat stretch at k_cur = 5 (steps 1,000–1,600, loss ~0.8) before it broke through.
- **How this compares with Tier X.** The from-scratch A5 direct cells reach k\* 8–24 at L8 d128 after
  ~30–40k steps. The pretrained 0.6B model reached 8 in 4.4k steps and was still climbing. How far it gets
  within the 0.3B-token cap (~4× the probe's tokens) is what p_main measures.
- **lr.** 1e-4 was not obviously too low; the stall at k_cur = 5 resolved without an lr change. The lr
  pilot (3e-5, 1e-4, 3e-4) still decides per model.

## Consequences for the plan

- Tiers P and M run on the RTX PRO 6000. Measured costs replace the assumed 30% MFU. The four-model
  panel at the 0.3B-token cap costs about $21 including evaluation overhead, against the ~$35 budgeted.
- Tier M is cheap enough (~$2–3 per cell at the 1B-token cap) that both seeds are affordable.
- **Infrastructure fixes found on the pod.**
  - API-created pods need `PUBLIC_KEY` at creation (`pods.py create` sets it).
  - Ports change on every restart (`pods.py wait-ssh` reads them).
  - `common.sh` silently aborted on a fresh pod under `set -e` (fixed).
  - Detached jobs need `setsid` (large.sh and small.sh already use it).
