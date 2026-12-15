# B1 Stage 1: results (168 / 168 cells)

Completed 2026-11-24. 133.8 GPU-hours on one M4 Pro (MPS), 5.6 days wall-clock. Source: `runs/strand_b/b1_main/*/final.json`. Design: proposal §5.6, config `configs/strand_b/b1_main.yaml`.

## Setup

T1 = A5 word problem (NC¹-complete), T2 = Z60 (TC⁰). d = 128, 2 heads, k ≤ 128, 80k-step budget, length curriculum, constant LR with two ×0.2 plateau drops. Arms: D (direct), F (filler), CoT, CoT-echo. The CoT arm is the better of the two formats per cell. k\* = largest k with accuracy ≥ 0.9 at every evaluated k' ≤ k, from 512 fresh samples per k. k\* = 128 is censored (the cap). Seeds 1–2 restricted periodic monitoring evals to k ≤ 2·k_cur; training, curriculum and the final eval are unchanged.

Phase 0 gate: PASS (single-step accuracy 1.0 at k = 1 in all cells; Z60 learnable by D). No cell stopped on budget, so every k\* below the cap is a plateau estimate.

## k\* per cell

s0/s1/s2, median in brackets.

| Task | Arm | Pos | L2 | L4 | L6 | L8 |
|---|---|---|---|---|---|---|
| A5 | D | RoPE | 4/4/4 [4] | 6/6/16 [6] | 8/24/16 [16] | 24/8/24 [24] |
| A5 | D | NoPE | 3/4/4 [4] | 8/6/8 [8] | 6/16/16 [16] | 24/8/24 [24] |
| A5 | F | RoPE | 4/3/4 [4] | 4/6/8 [6] | 6/12/6 [6] | 8/12/12 [12] |
| A5 | F | NoPE | 3/4/4 [4] | 8/8/8 [8] | 8/8/16 [8] | 6/12/16 [12] |
| A5 | CoT arm | RoPE | · | 128 ×3 | 128 ×3 | 128 ×3 |
| A5 | CoT arm | NoPE | · | 128 ×3 | 128 ×3 | 128 ×3 |
| Z60 | D | RoPE | 128/64/96 [96] | 96/128/128 [128] | 128 ×3 | 128 ×3 |
| Z60 | D | NoPE | 128/64/64 [64] | 64/96/96 [96] | 128/96/128 [128] | 128/96/128 [128] |
| Z60 | F | RoPE | 32/16/32 [32] | 128 ×3 | 128 ×3 | 128 ×3 |
| Z60 | F | NoPE | 48/24/48 [48] | 96/96/64 [96] | 128/64/96 [96] | 128 ×3 |
| Z60 | CoT arm | RoPE | · | 128/32/128 [128] | 128/64/128 [128] | 128 ×3 |
| Z60 | CoT arm | NoPE | · | 128 ×3 | 128 ×3 | 128 ×3 |

Per format (s0/s1/s2):

| Task | Format | Pos | L4 | L6 | L8 |
|---|---|---|---|---|---|
| A5 | CoT | RoPE | 32/128/16 | 24/128/128 | 64/128/128 |
| A5 | CoT | NoPE | 128 ×3 | 128 ×3 | 128 ×3 |
| A5 | CoT-echo | both | 128 ×3 | 128 ×3 | 128 ×3 |
| Z60 | CoT | RoPE | 16/32/32 | 48/64/128 | 128 ×3 |
| Z60 | CoT | NoPE | 128 ×3 | 128/128/48 | 96/128/128 |
| Z60 | CoT-echo | RoPE | 128/16/128 | 128/64/128 | 128 ×3 |
| Z60 | CoT-echo | NoPE | 128 ×3 | 128 ×3 | 128 ×3 |

## Findings

1. **T1 direct is bounded.** Max A5 D or F k\* across all 48 cells is 24. All 48 stopped on plateau after both LR drops.
2. **T1 direct k\* rises with depth.** Per-seed values are noisy (A5 D at L8: 24/8/24), but the median log₂ k\* rises monotonically: 2.0, 2.6–3.0, 4.0, 4.6 at L = 2, 4, 6, 8. This is consistent with the H_C prediction (log k\* ≈ linear in depth). Width is not varied in Stage 1.
3. **T2 direct succeeds at the same depths.** Z60 D medians are 64–128 at every depth and position encoding. The T1 bound is therefore not a general learnability failure.
4. **Filler does not help.** A5 F ≤ A5 D at matched depth (median at L8: 12 vs 24). F ≈ D, as predicted.
5. **CoT removes the T1 bound.** The A5 CoT arm reaches the cap in all 18 cells (3 depths × 2 encodings × 3 seeds), against ≤ 24 for D: ≥ 5.3× direct k\*, a lower bound because of censoring.
6. **CoT shortfalls are trainability, not capacity.** 13 of 72 CoT-format cells stopped below the cap; 11 are RoPE. All 72 have teacher-forced per-step reliability ≥ 0.999, so every failure is in free generation at long k (input retrieval), not in state composition. Only two CoT-arm cells (both formats short) fall below the cap: Z60 L4 RoPE s1 (32) and Z60 L6 RoPE s1 (64). One configuration fails systematically: Z60 plain CoT with RoPE at L4 (16/32/32); CoT-echo fixes it on 2 of 3 seeds.
7. **NoPE is the more reliable CoT setting; RoPE the more reliable direct setting on T2.** CoT-format cells reach the cap in 34/36 cases under NoPE and 25/36 under RoPE. Z60 D/F under NoPE stall at 64–96 more often than under RoPE. Neither effect changes a T1/T2 or D/CoT contrast.

## Against the B-C1 decision rule

- Falsification conditions (1)–(3) are met on T1/T2: direct bounded on T1 and depth-dependent; direct high on T2 at the same depths; CoT ≫ direct on T1 in every cell and seed.
- **Not yet decisive:**
  - The H_A survival test is max(D, **D-int**) ≥ 0.8 × k\*(CoT). D is at most 24 against a CoT lower bound of 128, but D-int is not yet run.
  - Width is fixed at d = 128, so the width-insensitivity part of condition (1) is open.
  - k\*(CoT) is censored at 128, so all CoT/direct ratios are lower bounds.

## Next

- D-int on T1/T2 at the Stage-1 grid: the arm needed to close B-C1 on these tasks.
- Width at fixed depth (e.g. d ∈ {64, 128, 256} at L4 and L8) for condition (1).
- Raise the k cap for the CoT arm to remove censoring (cost grows with sequence length; CoT-echo at k = 256 is 771 tokens).

## Post-training layer stitching (zero-shot, 26 Nov 2026)

Re-run blocks x..y of a trained untied direct model r times (schedule 0..y, (x..y)×(r−1), y+1..L−1). No training. `src/ttc_reasoning/strand_b/eval/stitch.py`, results `runs/strand_b/b1_stitch/`. Seed 0 only, A5. Windows w ∈ {1, 2, 4}, r ∈ {2, 3}, every start position.

| Model | Baseline k\* | Best stitched k\* | Typical stitched k\* |
|---|---|---|---|
| L8 d128 RoPE | 24 | 24 (last layer ×2) | 0–4 |
| L8 d128 NoPE | 24 | 8 | 0–1 |
| L16 d128 NoPE | 64 | 48 | 0–12; collapses at w ≥ 2, r = 3 |
| L16 d128 RoPE | 64 | **96** (layer 12 ×2 or ×3; layers 10–13 ×2) | early layers 0–16, late layers ≈ baseline |

Confirmation on L16 RoPE (fresh samples, n = 2048, paired across schedules; SE ≈ 0.01):

| Schedule | depth | acc@80 | acc@96 | acc@112 | acc@128 |
|---|---|---|---|---|---|
| baseline | 16 | 0.981 | 0.830 | 0.134 | 0.014 |
| layer 12 ×2 | 17 | 0.986 | **0.962** | **0.556** | 0.041 |
| layer 12 ×3 | 18 | 0.982 | 0.961 | **0.629** | 0.063 |
| layer 12 ×4 | 19 | 0.968 | 0.940 | 0.570 | 0.072 |
| layers 10–13 ×2 | 20 | 0.982 | 0.926 | 0.397 | 0.045 |
| layer 13 ×2 | 17 | 0.981 | 0.809 | 0.127 | 0.016 |
| layer 9 ×2 | 17 | 0.885 | 0.569 | 0.102 | 0.019 |
| layer 5 ×2 | 17 | 0.815 | 0.473 | 0.049 | 0.018 |

Reading:
- Stitching is destructive almost everywhere: early layers, every L8 model, every NoPE model. Layers are not interchangeable steps by default.
- One exception: in L16 RoPE, layer 12 acts as a repeatable operator. Repeating it moves the 90% edge from about k ≈ 90 to about k ≈ 100. Accuracy at k = 112 rises from 0.13 to 0.56–0.63, beyond the longest training length (k_cur_final = 93). Gains saturate after the second application and decline slowly after that. This is a training-free length-extrapolation gain, but it is small (≈ +15–20% in k), from one model and one seed.
- Late layers of L16 RoPE are near-idempotent: repeating them leaves k\* at baseline, consistent with "layers as painters" style findings.
- Open: replicate on s1/s2 and on L10/L12; probe what layer 12 computes; stitch-then-heal (S1); compare against loop-trained models (B-loop) on test-time loop scaling.
