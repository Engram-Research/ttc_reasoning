# Strand B: remaining experiments (plan, 28 Nov 2026)

*What Strand B still needs to be a complete paper, written after two rounds of external review and the literature check (`literature.md` §2.5). Every experiment has a question, the cells, an estimated cost, and a decision rule fixed **before** it runs. Configs are written and tested but not launched; queuing is done on the other machine. Costs are GPU-hours from the median `train_h` of the nearest finished family in `runs_master.csv`. Several Tier X cells share one GPU.*

## 0e. Review round (launched 30 Nov, 23:39, local only)

A referee-style critique of the paper draft (30 Nov) asked for more seeds, same-platform patience pairs, a third E3 seed, a dense arm at 4× patience and the untried d64 head splits. Everything runs on the two local Macs, with no pods. Cells and machines:

| experiment | cells | machine | config | why |
|---|---|---|---|---|
| `b1_depth_form` | A5 L32, L24 cap 512, seed 2 | M4 Pro | `configs/strand_b/b1_depth_form_s2_local.yaml` | third seed for the concave depth law (0.47 → 0.05 per layer) |
| `b2_seeds_p1` / `b2_seeds_p4` | S4 L8 d128, seeds 3–6, 1× and 4× | M4 Pro | `configs/strand_b/b2_seeds_p{1,4}.yaml` | patience as a paired, same-platform difference |
| `b2_seeds_p1` / `b2_seeds_p4` | A5 L8 d128, seeds 3–6, 1× and 4× | M1 Pro | `configs/strand_b/m1/b2_seeds_p{1,4}.yaml` | same, for A5 (the L8 effect is inside the noise floor with seeds 0–2) |
| `b2_dense_p4` | A5 dense L8 d128, seeds 3–5, 4× | M1 Pro | `configs/strand_b/m1/b2_dense_p4.yaml` | dense labels at the larger budget, paired with `b2_seeds_p4` A5 |
| `b2_d64_heads` | PSL(2,7) L8 d64 4×16 and 8×8; S4 L8 d64 4×16; seeds 0–2, 4× | M1 Pro | `configs/strand_b/m1/b2_d64_heads.yaml` | the head split F5 says helps, never tried at d64 |

Launch: M4 `scripts/local/review_queue.sh` (3 workers); M1 `scripts/m1/run.sh` (2 workers, each walking the whole queue; works from the bundle `dist/ttc_m1_setup.sh` or a repo checkout). Rough durations at the measured MPS rates: S4/A5 L8 1× ~2–3 h per cell, 4× ~5–10 h, E3 L24/L32 seed 2 two to three days on the M4 (about 1 step/s with three workers). Not run: L48, 16× patience, d512 dense at a tuned lr, the S7 exposure dose-response (no GPU budget in this round).

Eval-only re-analysis done the same evening (fits.md F7 hinge fit, F8 same-platform patience, F9 holes with re-tests, F10 length extrapolation restricted to acc(K) ≥ 0.9): the depth law is concave; at L8 the patience effect is inside the noise floor; every model with a probe dip has a confirmed hole; "partial CoT retention on Z60 / S4" came from models that had not learned K and disappears under the filter (175 of 551 models kept).

## 0f. Review round results (2 Dec, pulled ≈ 11:30)

*Tables regenerated: 694 runs in `runs_master.md` (784 finished runs incl. extrapolation, `provenance.md`), fits `fits.md` F7/F8, figures `figures/fig6_e3_depth.png` and `figures/by_arch/`. Two E3 cells were still training and will not be finished for this write-up; they are listed in `not_included.md` and used nowhere.*

| experiment | result | consequence |
|---|---|---|
| `b2_seeds_p1/p4` A5 L8 s3–6 (M1 Pro) | 1× 24 / 32 / 16 / 16, 4× 48 / 32 / 24 / 24 (+2, 0, +1, +1 grid steps) | with seeds 0–2 (PRO 6000: −1, +1, +2) 7 A5 pairs |
| `b2_seeds_p1/p4` S4 L8 s3–6 (M4 Pro) | 1× 48 / 24 / 32 / 16, 4× 48 / 32 / 48 / 48 (0, +1, +1, +3) | 11 same-machine L8 pairs in total: −1 to +3, median +1, 8 up / 1 down (sign test p ≈ 0.04). A small, consistent gain at L8, each pair inside the noise floor |
| `b2_dense_p4` A5 L8 s3 (M1 Pro) | dense 4× 12 vs. direct 4× 48 (same seed, same machine). s4, s5 not run | one pair only; no support for dense helping at 4× |
| `b2_d64_heads` (4×; M1 → RTX 5090) | PSL(2,7) d64 4×16: 2 / 2 / 2; 8×8: 2 / 2 / 2. S4 d64 4×16: 48 / 24 / 12 | the d64 PSL(2,7) floor is not a head-split effect; S4 within noise of 2×32 (1×: 24 / 6 / 12) |
| E3 `b1_depth_form` third seeds (M4 Pro) | L24 s2: plateau at k_cur 27, **k\* 24** after 64k steps. Not finished: L24 s3 (k\* 32 at 84k, peak 48, k_cur 62), L32 s2 (k\* 64 at 116k, peak 96, k_cur 140) | 9 finished cells. Log-linear 0.157 [0.102, 0.215]; hinge b₁ 0.408 [0.222, 0.592], b₂ 0.047; AIC 49.1 / 48.7 / 48.0 (log-linear / hinge / log₂ L): the hinge is no longer preferred over the other forms, and both curved forms stay concave. "Every seed at L ≥ 16 reaches ≥ 192" no longer holds: a 4× L24 seed stalled at 24, like two 1× L24 seeds |

**Data fixes (2 Dec).** (1) On the M1 two queue workers both ran `b2_seeds_p1` A5 L8 s3 and s4 into the same run directories. s4: the complete execution (45k steps, k\* 32) had been copied into `b1_depth_form/` by mistake, which put a cap-128 1× cell into the E3 table; it is now in `b2_seeds_p1/`. The older mixed snapshot is quarantined, not deleted, in `runs/strand_b_stale/` (README there). s3: the finished execution's final.json / model.pt are kept (k\* 24); the unfinished duplicate's metrics.jsonl and ckpt.pt (k\* 48 at step 44k) are quarantined; with it the s3 pair would be 0 instead of +2 (stated in F8 and in the paper's Table 3). (2) `b2_seeds_p4` S4 s6 metrics.jsonl had two rows on one line (steps 138k, 139k); split, nothing else changed. (3) `eval/provenance.py` now maps the pod's env label "RTX 5090 (CUDA)" to the RTX 5090 machine (the 9 d64 runs had been left out of the machine counts).

## 0g. Format controls, cross-training, E3 L24 s3 and L32 s2 (3 Dec)

*Tables regenerated (3 Dec, evening, after the last run finished): 750 runs in `runs_master.md`, 847 finished runs in `provenance.md`. Numbers: `fits.md` F11 (per seed, steps, tokens), `evals.md` (2,048-word re-scoring), F7, F8, T2. Formats: `methods.md` §1.4. `paper_draft.md` was not changed.*

**Question.** CoT differs from direct in two ways: a longer supervised output, and states that are written and read back. And a CoT gain can come from training or from the trace at inference. 54 runs, A5 d128 2 × 64, fp32, cap 128, seeds 0-2, all on one RTX 5090 pod (same-machine baselines). 42 stopped on plateau, 12 are complete, none failed or hit a step cap.

| arm | L8 RoPE 1× | L8 RoPE 4× | L4 RoPE 1× | L4 NoPE 1× |
|---|---|---|---|---|
| direct | 32 / 6 / 24 | 32 / 16 / 32 | 12 / 8 / 12 | 8 / 6 / 8 |
| direct, 8192 tokens per step | not run | 32 / 12 / 32 | not run | not run |
| `fill_states` | 4 / 6 / 8 | 6 / 12 / 12 | 4 / 4 / 6 | not run |
| `copy` | 6 / 12 / 8 | 8 / 8 / 12 | not run | 6 / 4 / 4 |
| CoT | ≥128 ×3 | not run | not run | ≥128 ×3 |
| CoT-echo | ≥128 ×3 | not run | ≥128 ×3 | not run |
| `both`, direct mode | 8 / 16 / 12 | 12 / 24 / 16 | 8 / 6 / 6 | not run |
| `both`, trace mode | 48 / 64 / 32 | 96 / ≥128 / 64 | 32 / ≥128 / ≥128 | not run |

- **Output length without state feedback gives no CoT-like gain.** `fill_states` and `copy` are at 4–12 in every cell; CoT and CoT-echo reach the cap in every seed run. At L8 1×, `copy` s1 (12) is above direct s1 (6) and `fill_states` s1 ties it (6); in every other same-seed pair both are below direct.
- **Trace at inference, weights fixed.** Trace mode / direct mode of the same `both` model: L8 1× 6.0 / 4.0 / 2.7, L8 4× 8.0 / ≥5.3 / 4.0, L4 1× 4.0 / ≥21.3 / ≥21.3. Up in all nine models. The smallest ratio is the size of the largest same-seed spread between machines (T2).
- **Trace training and the direct skill.** `both` direct mode against the 8192-token direct control (L8 4×): 12 / 24 / 16 vs. 32 / 12 / 32, higher in one seed of three. At L4 it is below direct in all three seeds, but direct has twice the direct tokens per step there and no 8192-token control was run. No evidence of a gain; not a measurement of harm.
- **Shared model against CoT-echo alone.** Trace mode reaches the cap in 1 of 3 seeds at L8 4× and 2 of 3 at L4; CoT-echo alone in all six 1× runs. At L8 the median trace k\* went 48 → 96 with patience, so the 1× values were partly the stopping rule. The trace mode has half the tokens and a shared stopping rule, and these are not separated.
- **Re-scoring at n = 2,048** (`evals.md`, 72 model-mode pairs: the 54 runs, the `both` runs in both modes, and 9 `b1_main` runs): k\* equals the final evaluation in 71. The exception is `fill_states` L8 4× s2: accuracy at k = 12 is 0.908 at n = 512 (k\* 12) and 0.894 at n = 2,048 (k\* 8). The table above and F11 keep the n = 512 values, as for every other run; no reading changes.
- **Limits.** One group, one width, three seeds, L4 at 1× patience only, `fill_states` and `copy` at L4 under one encoding each.

**Patience pairs.** The direct baselines add three same-machine A5 L8 pairs (+0, +3, +1 grid steps). 14 L8 pairs in total (10 A5, 4 S4): −1 to +3, median +1, 10 up / 1 down / 3 ties (sign test p ≈ 0.01; before: 11 pairs, 8 up / 1 down, p ≈ 0.04).

**E3 L24 s3 finished** (M4 Pro, 3 Dec 08:58): plateau at 215k steps, k_cur 210, **k\* 192**. §0f said it would not be finished for this write-up; it now has a final evaluation, so by the inclusion rule it is in F7. Ten E3 cells, L24 ≥512 / 256 / 24 / 192. Log-linear 0.157 [0.107, 0.212], hinge b₁ 0.405 [0.250, 0.577], b₂ 0.047 [0.031, 0.063], AIC 53.6 / 52.8 / 52.2 (log-linear / hinge / log₂ L); the reading of §0f is unchanged.

**E3 L32 s2 finished** (M4 Pro, 3 Dec 17:28, 64 h): plateau at 269k steps, k_cur 473, **k\* 384** (accuracy 0.998 at 384, 0.79 at 512; it did not reach 512). Eleven E3 cells: L8 32 / 8, L16 192 / 192, L24 ≥512 / 256 / 24 / 192, L32 256 / 384 / 384; medians 20 / 192 / ≥224 / 384.

- **The E3 rule outcome changes.** Median L32 is now 2 grid steps above L16, so the branch "the 1× break was optimisation" is met; with two seeds (median 320) neither branch was. It is met exactly at the threshold and this one seed decides it: a k\* of 256 would have left it at neither. The seed was queued in the review round, after the two-seed outcome was known. It ran to its stopping rule and was not selected.
- **Fits (11 cells).** Log-linear 0.155 [0.111, 0.201]; log₂ L 1.998 [1.383, 2.650]; hinge b₁ 0.398 [0.219, 0.581], b₂ 0.059 [0.037, 0.082]; AIC 57.9 / 57.0 / 56.4 (log-linear / hinge / log₂ L). Seed-mean log₂ k\* per layer 0.448 (L8 → L16) and 0.050 (L16 → L32). The AICs still do not separate the forms; growth past L16 is positive and much slower than before it. The L24 median (≥224) is below the L32 median, with L24 spanning 24 to ≥512.

No Strand B training is running. Nothing further is queued for this write-up.

**Median fix (3 Dec).** `plot_e3.py` and the stitching summary took the upper middle value for even counts. Both now use the true median: the `fig6_e3_depth.png` lines agree with F7 (L8 20, L24 224), and one stitching row changes (`p_stitch_ctrl` L12 d640, median 12 → 10). `plot_by_arch.py` now skips the `blend` runs (it crashed on them).

**Cross-training (`blend`, `configs/strand_b/m1/crosstrain.yaml` and `blend_parity.yaml`, M1 Pro, seed 0 only).** Does half Z60 or S4 training help A5? L8 d128 2 × 64 RoPE, direct, group tag, constant lr. Every run stopped on its token budget, so every k\* is a lower bound. These runs are not in the master table (one curve per group).

| run | tokens (M) | steps | A5 k\* | A5 k_cur | other group |
|---|---|---|---|---|---|
| phase 1: A5 alone (`half_A5`) | 328 | 20k | 16 | 18 | |
| phase 1: Z60 + A5 | 328 (half A5) | 20k | 6 | 8 | Z60 16 |
| phase 1: S4 + A5 | 328 (half A5) | 20k | 6 | 8 | S4 16 |
| phase 2: A5 after A5 | +328 | 20k | 24 | 27 | |
| phase 2: A5 after Z60 + A5 | +328 | 20k | 8 | 8 | Z60 0 |
| phase 2: A5 after S4 + A5 | +328 | 20k | 8 | 12 | S4 0 |
| A5 alone, no restart (`single_A5`) | 800 | 49k | 32 | 41 | |

One seed, inside the seed spread of a single A5 L8 cell (T2): no sign that the second task helps A5. The second task's skill is gone after phase 2.

**Generators.** `results_table` writes one row per mode for `both` runs; `analysis` has F11, and F8 / T2 include the `b3_formats` direct runs; `eval_summary` has the format re-scoring. `figures/by_arch/` is unchanged by `b3_*` (no periodic curves).

## 0a. Decision rules scored (28 Nov, evening)

*Every rule below was fixed in this file before its runs started. Numbers: `fits.md` (F5, F6, T3), `runs_master.md`, `evals.md`. Two results change headline claims (E5, B-C4 continuation); two remove support for a claim (E6, `b1_dense`).*

| Experiment | Result | Rule outcome | Consequence |
|---|---|---|---|
| **E5** 4× patience (24 cells, complete) | A5 L8 24 → 48, L16 64 → ≥ 128 ×3, L24 24 → ≥ 128 ×3. S4 L8 24 → 64, L16 32 → ≥ 128 ×3. PSL(2,7) L8 8 → 8, L16 48 → 64, d64 2 → 2 (medians, 1× → 4×) | **> 1 grid step in A5 and S4**. A5 L24: 3 of 3 seeds ≥ 96 | The 1× ladder is **budget-limited** for A5 and S4: "plateau ⇒ capacity" fails there. The L24 break was optimisation. B-C2(i) levels, the L8–24 flattening and the S4 vs. A5 comparison are re-stated at 4×. PSL(2,7) is the one group where 1× plateaus hold |
| **E4** Pythia-410M ladder (14 of 15 cells at the time; the 15th is in §0c) | Best-lr k\*: step0 ≥ 32, step1000 ≥ 32 (both token-capped, still rising), step8000 16, step36000 12, step143000 16 (plateau) | ρ = −0.79 (rule ≤ −0.8: **missed by 0.01**); k\*(143k) = 16 = ½ k\*(step0) (met). Not within one grid step (second branch not met). Neither branch fires cleanly | Report the curve: k\* within 0.3B tokens falls by ≥ 2× between 2B and 17B pretraining tokens, then is flat. The step0 / step1000 values are lower bounds, so the drop is a lower bound too |
| **E4** Qwen3 low lr (2 cells) | 3e-5: 4; 1e-5: 3 (both plateau) vs. 3e-4: 16 | Rule (≥ 2× the 3e-4 value) **not met** | Lowering the lr does not close the gap; it widens it. Higher lr is untested |
| **B-C4 continuation** (p_cont3–5) | Qwen3-0.6B pretrained s1: 32 → 48 → 48 → 64 → 64 → **≥ 128** at 1.53B cumulative tokens. s0: 16 → 32 → 32 → 48 → 48 at 1.47B (token-capped, still rising). Random init: 64 at 0.36B, ≥ 128 at 0.56B | (no pre-set rule for the asymptote) | B-C4 changes from "pretraining lowers k\*" to **"pretraining slows learning A5 by ≈ 3× in tokens"**: at matched tokens the ratio is still ≤ ½, but s1 reaches the cap. The `p_main` s0 "plateau" at 16 was not a limit either. s0 is capped while improving → continue (memory rule) |
| **E6** D-int controls (12 cells, complete) | A5 linear removal: L4 3 / 12 / 6, L8 8 / ≥ 16 / 12 vs. geometric medians 4 (L4) and 6 (L8). Z60 D-int: L4 48 / 4 / 24, L8 48 / 8 / 2 vs. Z60 direct ≥ 128 | Linear ≥ 2× geometric: **met at L8** (12 vs. 6), not at L4 (6 vs. 4). Z60 D-int < ½ Z60 direct: **met at L4 and L8** | **The D-int recipe fails on the easy control**, so the A5 D-int null says nothing about A5. B-C1's D-int row is withdrawn as evidence; the direct and filler arms carry B-C1 alone |
| **E1** heads vs. attention width (42 of 63; L4 rows cut) | RoPE L8 medians at attention width 128: 1 head 32, 2 heads 24, 4 heads 32, 8 heads 48. NoPE flat (16–24) | RoPE: heads b = 0.37 [0.05, 0.73] → **"heads matter"**, width c ≈ 0. NoPE: heads ≈ 0, width c = −0.27 [−0.47, −0.07] (wider attention lowers k\*) | Heads row becomes Verified under RoPE, with a CI whose lower end is near 0, at 1× patience (budget-limited at L8, E5) |
| **E2a** d64 operator size (18 cells) | PSL(2,7) d64 L8: 2 / 2 / 2 with 1 × 64 heads and with a 16× MLP (and at 4× patience). S4: 16× MLP 32 / 16 / 48 vs. baseline 24 / 6 / 12; 1 × 64 heads 6 / 32 / 6. A5: 32 for both vs. baseline 24 | PSL(2,7): neither variant → **residual width**. S4: **MLP**. A5: within one grid step | The PSL(2,7) d64 collapse is a residual-width limit, not head or MLP size; S4 at d64 is MLP-limited |
| **E2b** S5 ladder (15 cells) | S5 medians L2 / 4 / 8 / 16: 4 / 4 / 8 / 24. A5 4 / 7 / 24 / 64; PSL(2,7) 4 / 6 / 8 / 48 (same 1× protocol). d64 L8: 2 / 2 / 2 | Order rule (A5 ≥ S5 ≥ PSL(2,7)) **fails**: S5 is the lowest at L16. "S5 ≈ A5" also fails | Group order does not set the intercept monotonically within the non-solvable class under final-answer supervision. S5 (with A5 as an index-2 subgroup) is harder than both. All at 1× patience |
| **`b1_dense`** (45 cells, complete) | A5 d128 RoPE dense vs. direct: L2 4 vs. 4, L4 8 vs. 7, L8 16 vs. 24, L16 12 vs. 64. d512: dense 6 / 16 / 8 at L2 / 4 / 8; direct 6 / 8 / 8. NoPE d512 similar | Dense supervision **does not raise** k\* at 1×, with one exception (d512 L4: 16 vs. 8); at d128 L8/L16 it is lower | The 2–5× level gap to He et al. is not supervision under our protocol. d512 is below d128 for both labels (L8: 8 vs. 24), which suggests lr 1e-3 is too high at d512. Write-up §4.3 becomes one limitation paragraph |
| **`b1_groups_a5`** (21 cells) | A5 d128 L2 / 4 / 16: 4 / 8 / 64 (cloud) vs. 4 / 6 / 64 (local) | Same within one grid step | The cross-platform group comparisons stand at 1× |
| **`b1_cot_scaling`** (k cap 2048) | Plain CoT RoPE: L2 8 / 16 / 16, L4 8 / 16 / 16, L8 ≥ 2048 ×3. CoT-echo: L2 32 / 8 / 16, L4 384 / 512 / 32, L8 ≥ 1536 / 512 / ≥ 1024. NoPE plain CoT: L2 4 / 4 / 8, **L4 192 ×3** | (no pre-set rule) | CoT is not unbounded at shallow depth. At L8 the grid says ≥ 2048, but the fine-k probe finds dips below 0.9 in 2 of 3 plain-CoT seeds (min 0.59, 0.87). Continuation legs of CoT-echo L8 made k\* worse (1536 → 768, 1024 → 32; holes) |
| **E7** probes, all saved CoT models (104 at cap 128, 26 at cap 2048) | At cap 128: failures in RoPE plain CoT (19 of 38 models), RoPE CoT-echo (6 of 30), NoPE plain CoT (2 of 18), none in NoPE CoT-echo (18). At cap 2048 nearly every model has a first k below 0.9 (23 of 24), mostly edges. Holes only under RoPE (S4 plain CoT 2, A5 plain CoT 4, A5 CoT-echo 3) | — | **Corrects §4**: failures are not RoPE plain-CoT only. Holes are RoPE-only |
| **B-C5** interventions (131 CoT models) | Corrupting the written state: the answer follows the corrupted state in median 0.89–1.00 of cases per cell; foreign traces retain ≤ 0.11 of the CoT gain. Linear probe for the answer at SEP: ≤ 0.05 at every layer (chance 0.017–0.042); positive control s₁ = 1.00 | H_A **falsified** in 125 / 131 models; the 6 others are "mixed" (follow 0.67–0.89, retention ≤ 0.11) | CoT models compute on the written state, and the answer is not present before the trace. B-C5 is answered |
| **B-C6b** length (551 models) | Median retention at 1.5 × K: direct 0.02–0.16, CoT and CoT-echo 0.00–0.04, except Z60 plain CoT RoPE 0.82 and S4 plain CoT RoPE 0.56 | Prediction "CoT and loops retain" **falsified**; "direct falls off" verified | No arm extrapolates in length on non-solvable groups. The two exceptions are solvable groups under RoPE |
| **Loop fixed point** (15 looped models) | Fixed-count loops: accuracy at 8× the trained loops 0.01–0.97 (median ≈ 0.08, 12 models); the read-out direction stops changing (turn → 0) while ‖h‖ grows 7–220×. Random-count loops (u1rr): 0.93–0.99 at 8× | — | Extra loops converge to a fixed read-out that is wrong unless loop count was randomised in training: convergence, not divergence |
| **B-C6c** T6 class transfer (21 cells + rerun `b3_t6_short`, 21 cells + pilot) | Train on Z12 / S4 / AGL(1,7): k\* 32 in-distribution for CoT and CoT-echo. Original grid: A5 and PSL(2,7) 0 in all 18 cells, but k = 1 accuracy there is 0.22 / 0.14 (single-step check failed). Rerun with 25 % short S7 words: k = 1–2 ≥ 0.95; A5 32 in 1 of 12 CoT/CoT-echo runs, 3–8 in 5, 2 in 6; PSL(2,7) ≤ 3; direct 2. 1 % A5 control: CoT RoPE 32 everywhere, CoT-echo 6, direct 3 | CoT retention ≥ 0.8: **inconclusive** | No further T6 runs; reported as inconclusive / future work. B-C6a (T3/T4 strategy novelty) is scored in §0c |

## 0b. Layer-geometry probe (29 Nov, eval only)

*Not pre-registered. The predictions come from the Curse-of-Depth reading (Sun et al. 2025, `literature.md` §2.5) and were written down before the probe ran. `eval/layer_geometry.py`; tables in `evals.md` ("Layer geometry"). Per layer at the read-out position: angular distance and relative update ‖Δh‖/‖h‖. Summaries are over layers 2..L, because layer 1 updates the near-zero embedding.*

| Prediction | Result | Outcome |
|---|---|---|
| Seeds stuck at 1× patience leave deep layers idle; 4× seeds use all of them | A5 L24, k = 8: stuck 1× seeds s1/s2 (k\* 24) have 4.1 and 9.8 effective layers of 23 and a middle-third angle of 0.033/0.043. The seeds at ≥ 128 (1× s0 and 4× s0–s2) have 14.9–16.4 and 0.032–0.085. Same in `b1_aspect` L32 d64: the stuck seed has 12.4/31 against 22.3 and 22.9. | **Supported as a correlate** (3 stuck models; one 4× seed overlaps on the angle). It doesn't show that idle layers *cause* the plateau. |
| Pythia base checkpoints lose deep-layer activity with pretraining, where E4's k\* falls (step1000 → step8000) | Effective layers of the base checkpoints step0 → step143000: 18.6, 17.3, 21.5, 21.8, 20.8 of 23. The 2nd-half angle shows no collapse (0.06–0.11). | **Falsified** on task inputs. Caveat: task tokens are off-distribution for a base model. |
| Continuation legs restore deep-layer activity in pretrained Qwen3-0.6B | s1: effective layers 10.8 → 10.6 → 8.6 → 7.8 → 7.2 → 9.3 of 27, and the middle-third angle stays at 0.013–0.018, while k\* goes 32 → ≥ 128. | **Falsified**. k\* rises without more layers doing work. |
| Stitching tolerance follows small per-layer updates | Within a model, windows with smaller updates hurt less when repeated: Spearman ρ < 0 in 10 of 13 screens, median −0.32. Across models there is no clean relation (SmolLM2 median ratio 0.07, tolerance 0.97; random-init Qwen 0.09, tolerance 0.65; L12 d640 0.16, tolerance 0.06–0.10). | **Within-model only.** Tolerance is confounded with the baseline k\*: pretrained screens sit at baseline 12–24, where staying on the same coarse grid step is easier. From-scratch models at baseline 64 show depth matters (L32 d384 0.46–0.54 vs. L12 d640 0.06–0.10; random-init Qwen L28 0.65), so pretraining isn't needed for tolerance. Pretrained vs. scratch at the same baseline k\* is not measured. |

Consequence: the Curse-of-Depth mechanism is not supported for B-C4. The pretraining slowdown isn't visible as idle layers, either in the base checkpoints or across continuation legs. For the 1× plateau it stays a descriptive correlate, worth one sentence in §4.2 of the write-up, not a mechanism claim. The LayerNorm-scaling control for E3 stays conditional on L32–48 stalling.

## 0c. Results landed 30 Nov

*Pulled 30 Nov ≈ 14:00. Tables regenerated (652 runs in `runs_master.md`, 15 running in `not_included.md`; B-C6 in `evals.md`; E3 in `figures/fig6_e3_depth.png`). One rule is scored (B-C6a). The rest are partial grids: their numbers are reported, their rules are not applied until the grid is complete.*

**Recipe note (E3).** E3 as run is the 28 Nov re-plan (`b1_depth_form_local.yaml`, `_local_fill.yaml`, `remote/b1_depth_form_s1_{a,b}.yaml`): the `b1_patience4` recipe (lr 1e-3, warmup 200, 4× patience) at cap 512 and depths L8 / 16 / 24 / 32, seeds 0 and 1. The §E3 text below (lr 3e-4, warmup 2000, L24 / 32 / 48, 3 seeds) is the original plan; those cells in `remote/b1_depth_form.yaml` were not launched. Their run names carry no lr tag and are identical to the lr 1e-3 cells (same experiment name), so launching that config would land in, or resume, the existing directories. `b1_cap512_s4` uses the same recipe for S4.

| Experiment | Result | Rule outcome | Consequence |
|---|---|---|---|
| **B-C6a** strategy novelty (`bc6a_strategy` 42 cells at 1×; `bc6a_t4_patience4` 21 T4 cells at 4×; all complete) | **N4 (backward query) k\* = 0 in all 54 cells without the control.** T3: CoT n1 / n3 32 / 32 ×6; CoT-echo n1 32 ×6, n3 32 ×3 (RoPE), 32 / 24 / 16 (NoPE); direct 8 / 6 ×6. T4 at 1×: only plain CoT RoPE s1 learns it (32 / 32). T4 at 4×: CoT RoPE 32 / 32 ×3, CoT-echo RoPE n1 32 ×3 with n3 4 / 3 / 8, direct ≤ 2, NoPE 0 in all 9 (and in all 9 at 1×). Control (5% backward queries in training): T3 n4 CoT 12, CoT-echo 24, direct 2; T4 2–3. N2: T3 ≤ 0.03, T4 0.14–0.20 (chance 1/6) | CoT retention − D retention at N4 > 0: **falsified** (CoT 0 everywhere; T3 difference 0, T4 D not learned) | No strategy novelty for either arm; backward queries are learnable once seen (control), so the null is about novelty. CoT keeps N3 (unseen adjacent combinations) on both tasks. T4 needs RoPE (NoPE 0 / 18) and, for CoT-echo, the 4× budget. B-C6 is now answered in all three parts: no extrapolation in strategy, length or class |
| **E3** depth law at 4×, cap 512 (4 of 8 cells) | A5 L8 32 / 8, **L16 192 / 192** (s0 / s1, plateau, uncensored). Running, last periodic k\*: L24 192 / 128, L32 32 / 128 (L32 s0 reached 128 at step 138k; after the curriculum moved to k 210 its k\* fell to 32–64 with training loss up from 0.04 to 0.7–0.9; one transient eval at 0 at step 135k) | Rule (median L32 vs. L16) **not yet applicable** | L32 s0 is losing k\* while training: if it stays down, the LayerNorm-scaling control (§0b) becomes relevant. The 4× L16 value at cap 128 (≥ 128 ×3) was the cap: the law continues to at least 192 at L16. L8 at cap 512 matches L8 at cap 128 (48 / 12 / 48) seed by seed within one grid step |
| **E5 follow-up** S4 at 4×, cap 512 (3 of 6 cells) | L8 64 / 32 (s0 / s1). L16 s2 **16** (plateau at 1.0B tokens). Running: L16 s0 / s1 at 128 / 96, L8 s2 at 32 | (no pre-set rule beyond E5's) | An S4 L16 seed stuck at 16 under 4× patience: seed bimodality is not only a 1× effect. Wait for s0 / s1 before restating the S4 level |
| **E1 at 4×** heads (`b1_shapes_p4`, 6 of 12 cells) | Attention width 128: 1 head 8 / 32, 2 heads 48 / 16, 4 heads 8, 8 heads 16 (s0 / s1) | F5 rule **not yet applied** | So far no ordering by heads, and a 4× seed spread within a shape. The 1× "heads matter under RoPE" stays the only heads result until the grid completes |
| **E4** last seed-0 cell and seed 1 (2 of 6) | step36000 lr 3e-5 (s0): ≥ 12 (token cap); best lr unchanged (12), ρ unchanged (−0.79). step0 lr 3e-5 s1: ≥ 32 (token cap), as s0 | §0a verdict unchanged | Seed 1 at step1000 / 8000 / 36000 / 143000 running |
| **B-C4** Qwen3-0.6B s0 leg 5 (`p_cont5`) | Running (last periodic k\* 32 at step 5000, curriculum at 72) | — | — |

## 0d. Results landed 30 Nov, evening

*Pulled 30 Nov evening. 667 runs in `runs_master.md`; 3 running (Pythia seed 1 step8000 / step36000, Qwen3-0.6B s0 leg 5) and one crashed in `not_included.md`. New fits: `fits.md` F5b (heads at 4×) and F7 (E3, cap 128 vs. cap 512). The Pythia table T3 now shows seed 0 only, with seed 1 listed separately: before this fix a seed-1 cell overwrote its seed-0 twin in the lr columns (step143000 lr 3e-5 showed 12 instead of 16); the best-lr column and ρ were unaffected.*

| Experiment | Result | Rule outcome | Consequence |
|---|---|---|---|
| **E3** depth law at 4×, cap 512 (8 cells, complete; L48 and the lr 3e-4 cells not run) | A5 L8 32 / 8, L16 192 / 192, **L24 ≥ 512 / 256, L32 256 / 384** (medians 20 / 192 / ≥ 384 / 320). Log-linear slope on these cells 0.174 [0.128, 0.221] per layer; power law AIC 35.9 vs. log-linear 39.8 | Median L32 is 1.5 grid steps above L16 (needs 2 for "optimisation", ≤ 0 for "saturates"): **neither branch** | The law does not saturate at L16 and reaches ≥ 256 in every cell at L24–32. Whether it keeps rising past L24 is not resolved with 2 seeds. The 4× slope brackets Merrill & Sabharwal's 0.208. L32 s0 lost k\* twice right after curriculum advances (k_cur 210 and 315, loss up to 1.6) and recovered both times, so deep cells need the long patience to read their edge. The LayerNorm-scaling control is not needed for the verdict |
| **E5 at cap 512, S4** (6 cells, complete) | L8 64 / 32 / 48; **L16 1 / 128 / 16**. s0 reached periodic k\* 192 at k_cur 210, then diverged at k_cur 315 (loss 0.03 → 0.69); s2 stalled at k_cur 18. At cap 128 the same recipe (identical below k 128) gave ≥ 128 ×3 | (no pre-set rule) | S4 L16 reaches ≥ 128 in 4 of 6 runs at 4×; the other two are optimisation failures. "S4 overtakes A5 at L16" is withdrawn as a level statement; S4 ≥ A5 at L8 holds at both caps |
| **E1 at 4×** heads (12 cells, complete; F5b) | Width 128: 1 head 8 / 32 / 24, 2 heads 48 / 16 / 48, 4 heads 8 / 48 / 64, 8 heads 16 / 48 / 64; b = 0.28 [−0.10, 0.69]. Same shapes at 1×: b = 0.37 [−0.03, 0.75] | b's CI includes 0 at both budgets → **"no effect beyond the noise floor"** (E1 rule, final branch) | The 1× "heads help under RoPE" (F5, CI [0.05, 0.73]) depends on the 2-head attention-width variants and is not reproduced at fixed width. B-C2 heads row becomes "not answered"; point estimates stay positive |
| **E4** seed 1 (4 of 6) | step0 lr 3e-5 ≥ 32, step1000 lr 1e-4 ≥ 32 (token caps), step143000 lr 3e-5 12 (seed 0: 16) | §0a verdict unchanged (seed 0 sets ρ) | Seed 1 replicates the shape: token-capped ≥ 32 before 2B pretraining tokens, ≤ 16 at 300B |
| **B-C4** Qwen3-0.6B s1 leg 5 (`p_cont5`) | ≥ 128 (censored) at 1.53B cumulative tokens (already in §0a) | — | s0 leg 6 stopped unfinished, not used |

## 0. What the paper rests on, and where it is thin

| Claim (ledger) | Current support | Weakness a reviewer will find | Fixed by |
|---|---|---|---|
| B-C1: one pass is bounded on A5, CoT is not | Strong, but **Covered** (He et al. 2026) | Not ours; only the plateau protocol is new | nothing more needed |
| B-C2(i): depth law under final-answer supervision | 3 seeds per cell, censoring-aware | Where it ends (L ≥ 20) is undecided: optimisation or capacity? | E3, E5 |
| B-C2(ii): width vs. heads | F2/F3 | Heads and attention width are **collinear** in b1_heads, and the baseline is local while the variants are local too, inside the T2 noise floor | **E1** |
| Group ladder: S4 bounded like A5, PSL(2,7) collapses at d64 | 1 protocol, 3 seeds | The d64 cells use 2 heads × 32, which confounds residual width with head width and MLP size. 2607.20594 says group *order* sets the wall, but our ladder has one non-solvable point per order | **E2** |
| B-C4: pretraining *lowers* k\* (Qwen3-0.6B 16–48 vs. random init 64 – ≥ 128) | 1 model, 2 seeds pretrained, 1 random | Our most novel claim, and the least controlled: lr chosen by a 15-min pilot on the pretrained model, one architecture, and amount of pretraining not varied | **E4** |
| B-C1 D-int arm restores nothing | 18 + 6 + Tier M/P runs | The geometric removal schedule (×1.5) differs from Deng et al.'s linear one; no positive control on Z60 | E6 |
| Plateau rule ⇒ capacity | 1× patience everywhere; b1_patience4 queued at 75 cells | 75 cells is mostly d64 PSL(2,7) at k\* ≤ 2 | E5 (trimmed) |
| B-C5: plain CoT fails through lookup | step_p 0.08 at k = 32 | Mechanism not shown; S4 plain-CoT L8 has unexplained "holes" | **E7** (eval-only) |

The Petty, Merrill & Sabharwal 2026 learnability framing and 2607.20594's group-order result make the group ladder and the pretraining result the two places where the paper can add something new. E2 and E4 are therefore the priority after the free diagnostics.

## 1. Required

### E7: eval-only probes (free, local; `eval/probe.py`)

- **Question.** Are the plain-CoT failures a smooth edge, or holes at specific lengths? If they are holes, is the cause the fixed relative offset of the x_t lookup?
- **Cells.** Every saved CoT and CoT-echo model at L4/L8 (A5, S4, PSL(2,7), Z60). Probe accuracy at every k in 1–128 (geometric step 1.12) with n = 512, then n = 2048 on the k\* bracket.
- **First result (28 Nov).** S4 plain CoT L8 RoPE s1 and s2 have **holes**, not edges. s1: acc 0.60 / 0.04 / 0.56 at k = 8 / 9 / 10, then 0.998 at k = 11–12, 0.07 at k = 17, 0.11 at k = 60 and 0.97 at k = 67. s0 has none (min 0.94). The A5 runs behave differently; see §4.
- **Decision rule.**
  - Holes only where per-step accuracy is non-monotone in k → report plain-CoT k\* under RoPE with its holes, and use "first k below 0.9" as its status, not an edge.
  - Then report per-step accuracy against step index t at fixed k. That tells us whether the failure is a function of k, of t, or of both.

### E4: does the amount of pretraining set the limit? (`p_pythia.yaml`, `p_lowlr.yaml`)

- **Question.** Is "pretraining lowers k\*" a property of pretraining, of Qwen3, or of our lr choice?
- **Cells.**
  - Pythia-410M at revisions step0 (= its own random init), step1000 (≈ 2B tokens), step8000 (≈ 17B), step36000 (≈ 75B) and step143000 (≈ 300B) × lr {3e-4, 1e-4, 3e-5}. These are full 0.3B-token cells, not a pilot: 15 cells.
  - Then a second seed at the best lr per checkpoint (5 cells; written after E4 seed 0).
  - Qwen3-0.6B pretrained at lr {3e-5, 1e-5}, warmup 500: 2 cells.
- **Cost.** p_main's Qwen3-0.6B legs take about 1.2 h per 0.3B tokens, and Pythia-410M is smaller: about 20 h + 7 h + 3 h ≈ 30 GPU-h on the large pod.
- **Code.** The `revision` field and the GPT-NeoX path are tested on a tiny GPT-NeoX (forward, loss, layer schedule, greedy decode). Pythia uses RoPE on 25 % of each head's dimensions with θ = 10 000.
- **Decision rule.** Take the best lr per checkpoint at matched tokens.
  - Monotone decline from step0 to step143000 (Spearman ρ ≤ −0.8 over the 5 checkpoints) and k\*(step143000) ≤ ½ k\*(step0) → B-C4 generalises across architectures, and **pretraining amount** is what lowers it. This connects to catastrophic overtraining (Springer et al. 2025) and loss of plasticity (Dohare et al. 2024).
  - k\*(step143000) within one grid step of k\*(step0) → B-C4 is Qwen-specific. Report it as such and drop the general claim.
  - Non-monotone (best at an intermediate checkpoint) → report the curve. That is a finding on its own.
  - Qwen3-0.6B at 3e-5 or 1e-5 ≥ 2× its 3e-4 k\* at matched tokens → the original B-C4 gap was partly the lr, and the ledger row is corrected.

### E2: operator size and group order (`b1_opsize.yaml`)

- **Question.** Is the PSL(2,7) d64 collapse about head width or MLP size? Does group order move the intercept within one complexity class?
- **Cells.**
  - (a) L8 d64 for PSL(2,7), A5 and S4: 1 head × 64 (head width restored), and 2 × 32 with a 16× MLP (MLP 1024 wide). The baseline (2 × 32, 4× MLP) exists in b1_groups and b1_groups_a5. 18 cells.
  - (b) **S5** (order 120, non-solvable, S5′ = A5): d128 ladder L2/4/8/16 plus d64 L8. 15 cells.
- **Cost.** b1_groups median 0.24 h per cell (1.9 h max at L16), so about 15 GPU-h.
- **Code.** S5 is in `tasks/groups.py` and the group-axiom and derived-subgroup tests pass.
- **Decision rule.**
  - (a) PSL(2,7) d64 reaches k\* ≥ 8 with 1 × 64 but not with the 16× MLP → head width. With the 16× MLP but not 1 × 64 → MLP capacity (operator table size). Neither → residual width. A5 and S4 show the change only if they are near their own limit at d64.
  - (b) 2607.20594 report that S5 (120 × 120 table) deadlocks under dense supervision unless an operator-first curriculum is used. Our curriculum starts at k = 2, i.e. it is already operator-first, so S5 here tests their account under final-answer supervision. Compare the S5 intercept at L8/L16 with A5 (60) and PSL(2,7) (168). If S5 lies between them in order (A5 ≥ S5 ≥ PSL(2,7), with medians at least one grid step from at least one neighbour), order sets the intercept within the non-solvable class, consistent with 2607.20594. If S5 ≈ A5, the A5 subgroup (index 2) dominates. Slope equality is tested as in B-C2(i): CI overlap with A5 on L2–16.

### E1: heads vs. attention width (`b1_shapes.yaml`)

- **Question.** Is the head-count gain (24 → 32 at L8) real once heads and attention width vary separately, on one platform?
- **Cells.** d_model 128 and MLP 512 fixed.
  - Heads 1/2/4/8 at attention width 128.
  - Attention width 64/256 at 2 heads.
  - 4 × 64.
  - All at L8 RoPE and NoPE, and at L4 RoPE: 63 cells.
- **Cost.** b1_heads median 1.4 h locally, about 0.5–1 h on the cloud: 30–60 GPU-h. If cost matters, drop L4 first (−21 cells).
- **Decision rule.** Interval regression of log₂ k\* on log₂ heads and log₂ attention width, with seed clusters.
  - A heads coefficient whose 90 % CI excludes 0 at fixed width → "heads matter".
  - CI including 0 and width excluding 0 → "attention width, not heads" (the F2 width effect is attention width).
  - Both include 0 → the heads row in B-C2 becomes "no effect beyond the noise floor", and that is final.

### E5: trimmed patience check (`b1_patience4_trim.yaml`, replaces `b1_patience4`)

- **Question.** Does 4× patience change k\* where claims depend on it?
- **Cells.**
  - L8 and L16 d128 × A5, S4 and PSL(2,7).
  - A5 L24.
  - PSL(2,7) d64 L8.
  - × 3 seeds: 24 cells, against 75 in `b1_patience4`.
- **Cost.** About 4× the 1× cells: ≈ 30 GPU-h, against ≈ 75 for the full version.
- **Same experiment name.** Run this **or** `b1_patience4`.
- **Decision rule.**
  - Median k\* at 4× ≤ one grid step above 1× in every group at L8/L16 → plateaus are capacity, and B-C2 stands as measured.
  - More than one grid step in any group → every claim from that group is re-stated with the 4× numbers, and the 1× ladder is reported as budget-limited.
  - A5 L24: if two or more seeds reach ≥ 96, the L24 "break" was optimisation.

## 2. Strongly recommended (cheap)

### E6: D-int controls (`configs/strand_b/b1_dint_controls.yaml`, local)

- **Cells.** A5 L4/L8 RoPE with a linear removal schedule (+1 step per advance, `removal_step: 1`), and Z60 L4/L8 D-int (never run): 12 cells, about 0.3–0.6 h each, local.
- **Decision rule.**
  - Linear A5 reaches ≥ 2× the geometric D-int k\* → our D-int null is schedule-specific. B-C1's D-int row is weakened to "geometric schedule".
  - Z60 D-int < ½ Z60 direct → the recipe fails even where the task is easy. The A5 D-int null then says nothing about A5.

### E3: where the depth law ends (`b1_depth_form.yaml`)

- **Question.** Does log₂ k\* keep rising past L16 with an optimiser suited to depth, and is the curve log-linear or power-law?
- **Cells.** A5 d128 L24/32/48 at lr 3e-4, warmup 2000, 4× patience, cap 512: 9 cells.
- **Cost.** L20/24 took 1.5–2 h at 1×. Deep cells at 4× are about 6–12 h each, so 50–90 GPU-h. This is the most expensive item. It can run after E4/E2 and is cut first.
- **Decision rule.**
  - Median k\* at L32 ≥ 2 grid steps above L16 → the "break" was optimisation. Refit F1 on L2–48 and compare log-linear with power-law by AIC.
  - Median at L32 ≤ L16 → the single-pass limit saturates in depth at d128 under this supervision. That is the paper's "where it breaks" headline.

## 3. Optional / later

- **T6 class transfer** (B-C6c, the only claim open in both our data and the literature). Needs an implementation:
  - train on solvable subgroups of S7 and test on A5/PSL(2,7) embeddings;
  - an in-distribution tuple control first;
  - CoT-echo and NoPE arms;
  - note the 7× sequence length of S7 permutation encodings.

  A separate paper-sized piece; not needed for the Strand B write-up.
- **Set up 27 Nov (not run): B-C6 a and c, and the local eval-only B-C5 / B-C6b.**
  - Tasks T3, T4 and T6 with novelty splits N1-N4 / N4c: `tasks/extrap.py`. Trainer `train/extrap_trainer.py`
    (grid `trainer: extrap`). Tests: `tests/strand_b/test_extrap.py`.
  - Configs: `bc6_pilot.yaml` (local learnability pilot, 6 cells), `remote/bc6a_strategy.yaml` (42 cells),
    `remote/bc6c_t6.yaml` (21 cells), queue `remote/queue_bc6.txt`. Not included: D-int, looped arms and W-TTC.
  - 300-step MPS check, CoT-echo L8: T6 reaches k = 1 accuracy 1.0 and 0.48 at k = 2. T4 is still at chance
    (0.2, chance 1/6), so run the pilot before the grids.
  - Eval-only, queued locally after E6/E1 (`scripts/local/chain_bc5_bc6b.sh`): `eval/length_extrap.py` (B-C6b:
    accuracy and retention at 1.25-2x the longest trained length, every Tier X model) and `eval/interventions.py`
    (B-C5: corrupt / foreign / shuffled traces at j = k/4, k/2, 3k/4, linear answer probe at SEP, acc vs p^k;
    Tier X CoT models, then Qwen3-0.6B CoT).
- **Loop reconciliation** (B-C3 vs. Sesodia et al. 2026, Kohli 2026):
  - iteration embedding and zero-init of the residual update;
  - loops tied to k;
  - a 4-layer block instead of 1–2.

  The field is crowded, and our loop results are a null under a fixed recipe. Report them as such; do not chase them.
- **Fixed-point probe of looped models** (`u1rr`): eval-only; ‖h_{t+1} − h_t‖ across loops. This tests whether extra loops collapse k\* because the iteration converges to a fixed point or because it diverges. It needs a small script.

## 4. E7 results so far (28 Nov, local, n = 512 per k, k = 1–128 in steps of ×1.12)

| Run | Accuracy below 0.9 at | Pattern |
|---|---|---|
| S4 cot L8 RoPE s0 | nowhere (min 0.94) | none |
| S4 cot L8 RoPE s1 | k = 8, 9, 10, 15, 17, 19, 27, 43, 54, 60 | **holes** (0.04 at k = 9, 0.998 at k = 11) |
| S4 cot L8 RoPE s2 | k = 6, 11–13, 15, 24, 27, 34, 60, 67 | **holes** |
| S4 cot-echo L8 RoPE s1 | nowhere | none |
| A5 cot L4 RoPE s0 | every k ≥ 48 (≈ chance) | **edge** |
| A5 cot L8 RoPE s0 | every k ≥ 94 (≈ chance) | **edge** |
| A5 cot L4/L8 RoPE s1 | nowhere | none |
| A5 cot L4/L8 NoPE s0, s1 | nowhere (min 0.98) | none |
| A5 cot-echo L8 RoPE s1 | nowhere | none |

Teacher-forced per-step accuracy, by quarter of the chain:

| Run, k | Mean | Quarters 1 / 2 / 3 / 4 |
|---|---|---|
| S4 s1, k = 9 (hole) | 0.49 | 1.00 / 0.61 / 0.03 / 0.08 |
| S4 s1, k = 11, 12 (no hole) | 1.00 | 1.00 throughout |
| S4 s1, k = 17 (hole) | 0.59 | 0.88 / 0.33 / 0.46 / 0.62 |
| S4 s1, k = 60 (hole) | 0.956 | 1.00 / 0.98 / 0.92 / 0.94 |
| S4 s1, k = 61, 67 (no hole) | 1.00 | 1.00 throughout |
| A5 L4 s0, k = 42 | 1.00 | 1.00 throughout |
| A5 L4 s0, k = 48 (edge) | 0.94 | 1.00 / 1.00 / 1.00 / 0.76 |
| A5 L4 s0, k = 64 | 0.85 | 1.00 / 0.96 / 0.82 / 0.60 |

**Reading.**
- In plain CoT every step at a given k looks x_t up from the same distance, k + 1 positions back. So if one unresolvable RoPE offset caused the failures, a hole k would fail at every step. It does not: early steps are perfect and late steps fail. **The offset hypothesis is rejected.** Failure depends on k and on the step index together.
- Holes are then per-step reliability that is non-monotone in k, amplified by compounding in generation. At k = 60, a per-step accuracy of 0.956 gives 0.956⁶⁰ ≈ 0.07 against an observed 0.11. A per-step dip that is invisible at short k decides the final answer at long k.
- The A5 failures are ordinary edges, also concentrated late in the chain.
- No failure appears in any NoPE plain-CoT or CoT-echo run probed, so this remains a RoPE plain-CoT phenomenon (13 runs probed; 4 failing, all RoPE plain CoT).
  - *Superseded (28 Nov evening, §0a)*: with every saved CoT model probed (104 + 26), failures also occur in RoPE CoT-echo and NoPE plain CoT. Only the **holes** are RoPE-specific.
- **Consequence for `b1_cot_scaling`.** A plain-CoT RoPE k\* read on a coarse grid can sit at a hole and understate or overstate the edge. Probe those runs before quoting them.

## 5. Still open after §0a

- ~~E3~~: complete 30 Nov evening (§0d) with two seeds, neither branch of the rule. With the third L32 seed (3 Dec, §0g) the "≥ 2 grid steps" branch is met, exactly at the threshold. L48 was not run.
- ~~E5 at cap 512 (S4)~~: complete (§0d).
- **Qwen3-0.6B s0** continuation (`p_cont5`) and the second Pythia seed at step8000 / step36000: stopped unfinished on 30 Nov; not used. Nothing is running.
- ~~E1 at 4× patience~~: complete (§0d), no effect beyond the noise floor.
- **D-int**: a recipe that passes the Z60 control is needed before any D-int claim; otherwise drop the arm.
- ~~B-C6a~~: scored 30 Nov (§0c), falsified.
