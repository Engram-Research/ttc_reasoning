# Strand B — claim register and internal audit


> **Superseded on width, depth-law novelty, stitching and loops by `04_reconciliation_and_plan.md`.** Read that file first; the rows below are the pre-reconciliation audit and are kept for the internal-data findings.

Working file for the literature-positioning audit. Source: `1-zip.zip` (Strand B repo snapshot, 27 Nov 2026), `research_notes/strand_b_proposal.md`, `research_notes/strand_b_results/*`, `runs_master.csv` (411 runs).

Status here is **internal** (does the repo's own data support the prose?). Literature status is in `01_literature_matrix.md`.

---

## 0. The one-line result

Strand B's headline — *direct single-pass answering on A5 is bounded by depth, CoT removes the bound, filler and internalisation do not* — is **already published**, on the same task family, with the same metric, by He et al., "Ceiling of a Task" (arXiv:2609.33134, 27 Sep 2026), and its empirical depth result is a replication of Li et al. 2024. What remains defensibly novel is narrower: the **quantitative depth law and its (non-)invariance across groups and width**, the **loop-vs-untied-depth negative result**, the **stitching exception**, and the **pretrained-vs-random-init comparison** — and three of those four currently fail their own pre-registered decision rules in the repo data.

---

## 1. Claim register (as written in `strand_b_proposal.md` §3, §7)

| ID | Claim as written | Evidence in repo | Internal status | Action |
|---|---|---|---|---|
| **B-C1** | A class-level weight change with direct answers (D, D-int, F) matches CoT in-distribution. | A5 d128 L2–8: D median k* = 4/6/16/24; D-int 3–8; F ≤ D; CoT ≥128 (18/18 cells) and ≥512 at L8 uncensored. Z60 D 64–128. | **Supported at Tier X, but not novel.** | Must be reframed as replication of 2609.33134 + Li et al. 2024. Keep D-int collapse as a contribution only if Deng et al. contradiction is resolved. |
| **B-C2(i)** | log2 k* = a + b·L; slope 90% CI excludes 0 on A5 and PSL(2,7). | F1: A5 RoPE b=0.178 [0.140,0.229] over L2–24; PSL b=0.265 [0.233,0.295]. | **Numerically true, but the fit is invalid over L2–24**: L24 median k* = 24 vs L20 = 96 (L16 = 64). Fitting a line through a non-monotonic set; R² falls 0.86→0.62 when L24 is added. | Redo as a piecewise / saturating fit, or restrict to the monotone range and report the L24 collapse as a separate optimisation-instability result. |
| **B-C2(ii)** | Width coefficient CI includes 0; width effect < one k-grid step. | F2: RoPE c = +0.257 [0.112,0.401] (excludes 0 → **fails the rule**); NoPE c = 0.000. Raw cells: L4 d64/128/256 = 6 / 6 / 8; L8 = 32 / 24 / 32. | **Fails its own decision rule under RoPE; "no width effect" is an underpowered null.** Seed spread at L4 d128 is 6–16 (2.7×), larger than the whole width effect. The n=12 regression has only 6 independent (L,d) cells. | Replicate width at ≥3 seeds per cell, pre-register a minimum detectable effect, and report RoPE/NoPE separately. Do not claim width invariance from this. |
| **B-C2(iii)** | Deepest trainable shape reaches ≥4× k* of L4 d256 at equal parameters. | L32 d64: 128/128/24 (2 censored); L64 d64: 128×3 (censored); L4 d256: 8/12/12. | **Passes only because of censoring** (cap 128) and one 24 outlier. At equal ~3M params, L32 d64 (1.59M) is not equal-parameter to L4 d256 (3.18M). | Re-run with a higher cap or report as a bound; fix the parameter matching. |
| **B-C2 (heads)** | Head count gives a bounded gain that does not depend on parameters; attention parameter count does not. | L8 d128 RoPE: 2×64 baseline 24 (8/24/24); 4×64 32 (32/48/32); 8×16 32 (32/32/48); 8×64 32 (32/48/32). NoPE: 24 / 16 / 24 / 16–24. | **Directionally supported under RoPE only.** 2 heads is the outlier; 4 and 8 heads are indistinguishable. "Attention parameters don't matter" survives (8×16 = 8×64), but the effect is RoPE-specific and n=3. | Keep as a Tier-X RoPE observation, not a general law. Needs NoPE replication and a seed-level test. |
| **B-C3** | Loops, repeated layers and untied depth are the same serial computation. | b1_loop: L8 u1 = 4/6/16 vs untied 24/8/24; L16 u1 = 6/8/32 vs untied 64/64/96; L32 u1 = 24/6/16. | **Fails the pre-registered reading** ("looped < untied ⇒ distinct parameters matter beyond depth"). But the comparison is confounded: looped models have 1/8–1/16 of the unique parameters and the same step budget. | Report as a **negative result with a parameter-matched control missing**. This is one of the few potentially novel pieces; needs an untied model with the same *unique* parameter count and a matched-FLOPs training budget. |
| **B-C3 (test-time loops)** | More loops at test time raise k*. | `loops_k_star` column empty; no test-time loop sweep in `runs_master.csv`. | **Not run.** | Do not claim. |
| **B-C3 (stitching)** | Layer repetition is destructive except one middle layer in L16 RoPE, which acts as a repeatable operator (+15–20% in k, training-free). | Seed 0 only. L16 RoPE layer 12 ×2: acc@112 0.13→0.56–0.63; k90 90→100. Paired n=2048, SE≈0.01. | **Single model, single seed, one window.** The effect is large relative to SE but the search is over 88 schedules (multiple comparisons) and only one model/seed. | Replicate on s1/s2, L10/L12, and pre-register the window. Otherwise a reviewer calls it a garden of forking paths. Check against Sun et al. "Transformer Layers as Painters" and McLeish "retrofitted recurrence". |
| **B-C4** | Pretraining does not change B-C1/B-C2 up to ~1.7B. | Panel (k*): SmolLM2-360M (32L) 12; Qwen3-0.6B (28L) 16/32; Qwen3-1.7B (28L) 16; Llama-3.2-1B (16L) 24. Random-init Qwen3-0.6B: 64 / ≥128. | **Contradicted in the strongest possible direction.** Random init is 4–8× *better* than the pretrained model at the same architecture; the deepest model is worst; the shallowest/ widest is best. By the proposal's own rule ("Llama exceeds both 28-layer models ⇒ B-C2 at scale fails"), B-C2 at scale **fails**. | Stop claiming "pretraining doesn't matter". Either (a) rerun with matched tokens + LR sweep + warmup/embeddings frozen, or (b) report the real finding: **pretraining can hurt on this task**, and the panel does not order by depth. |
| **B-C4 (panel ordering)** | SmolLM2 ≥ Qwen pair > Llama, ordered by depth not parameters. | At ~250–270M tokens: Llama 24 > Qwen 16 = Qwen1.7 16 > SmolLM 12. Exact reverse of the prediction. | **Falsified by the repo's own data.** | Rewrite §5.2 predictions post hoc only with a clear "we predicted X, observed Y" statement. Do not present the ordering as confirmation. |
| **B-C4 (CoT at scale)** | CoT reaches the cap. | Qwen3-0.6B CoT: k* ≥128 in 106M tokens. | **Supported.** | Can be kept, but 2609.33134 already reports chain-trained models reaching 1.0 at every length to 128. |
| **Group ladder** | S4 is unbounded above some L ≤ 8 (solvable shortcut); A5 bounded; PSL(2,7) same slope as A5. | S4 d128: L2 4, L4 8, L8 24, L16 32 (all plateau). A5 d128: L16 64. PSL d128: L16 48; fitted slope 0.265 vs A5 0.178 (90% CIs [0.233,0.295] vs [0.140,0.229] — disjoint). | **Contradicts the complexity framing twice**: (i) S4 is *bounded and harder* than A5 at L16 (32 vs 64), so the solvable group does not get the shortcut; (ii) PSL's slope is significantly steeper than A5's, so the slope is not class-invariant. | This is a real, publishable negative/anomaly result if framed as "learnability, not class, sets the intercept; the slope is PE- and task-dependent". It cannot be framed as confirmation. |
| **B-C5** | CoT computes on the written state, not steering. | Not run (no corruption/foreign-trace/probe data in `runs_master.csv`). | **Untested.** | 2609.33134 already runs erasing/truncation/shuffle interventions and proves the necessity/locality theorems. B4 as designed is a replication. |
| **B-C6** | CoT has no advantage on strategies never demonstrated; the per-step operation transfers across complexity class. | Not run (T6 not in CSV). | **Untested.** | This is the best remaining novelty if executed: complexity-class transfer (solvable → non-solvable) with known training data. Check whether any 2025–26 paper already does it. |
| **Method** | k* = largest k with accuracy ≥0.9 at every k' ≤ k on fresh samples. | Used throughout. | **Identical to 2609.33134's "tracked prefix t*"** (largest t with per-position accuracy ≥0.9). | Do not present the metric as a contribution; cite it. |

---

## 2. Internal inconsistencies a reviewer will find in the current draft

1. **The depth "law" is fitted through a collapse.** L2→L20 rises (4, 6, 16, 24, 48, 48, 64, 96) then L24 = 24. Two of three L24 seeds are at 24, one at 128. F1 reports b = 0.178 [0.140, 0.229] over 2–24. A line is not a law here. Either the L24 cells are an optimisation failure (then say so and exclude them) or the law is false.
2. **Width.** The prose says "width has no measurable effect"; F2's RoPE coefficient excludes zero and therefore fails B-C2(ii) as pre-registered. The raw cells are consistent with no effect, but the design cannot detect one because seed spread is 2.7×. This is a null result presented as a positive invariance.
3. **Pretraining.** "Pretraining doesn't matter" and "depth orders the panel" are both contradicted by the Tier P table. Random-init wins by 4–8×; the 32-layer model is worst. This is the single most dangerous row in the paper: it reads as a failed manipulation check, not a result.
4. **Group ladder.** S4 (solvable) is harder than A5 (non-solvable) at L16. PSL's slope is steeper than A5's, with disjoint 90% CIs. The "complexity class sets the slope" claim is not supported; only the intercept/ceiling story survives, and that is exactly 2609.33134's "ceiling" story.
5. **CoT is not uniformly better.** Z60 L4 RoPE: direct k* = 96/128/128, CoT = 16/32/32, CoT-echo = 128/16/128. On a TC0 task with a shallow shortcut, CoT *displaces* the shortcut and hurts. This is interesting and should be foregrounded, not buried under "CoT removes the bound".
6. **D-int is one recipe at one scale.** It collapses to 3–8 at Tier X and to 8–32 at Tier M (s0 32 lower-bound, s1 8). Deng et al. report successful internalisation; either the task is the difference (serial depth) or the recipe is. The draft cannot yet distinguish these.
7. **Hardware/data-stream noise is larger than several claimed effects.** Same A5 L8 d128 RoPE direct cell: local MPS fp32 24/8/24; cloud CUDA fp32 64/12/32; bf16 32/12/24. The "precision control" and the "width/head" effects live inside this noise floor.
8. **Censoring does load-bearing work.** L8 CoT (all 512), L32 d64 (2/3), L64 d64 (3/3), p_rand s1 (128) are censored. "≥4×", "unbounded", and "width invariant" all depend on censored cells.
9. **The pretrained "plateau" is not a plateau.** Qwen3-0.6B s0 stops at k*=16 after 262M tokens; the continuation leg reaches 32 at 565M and s1 reaches 48 at 409M. So the direct pretrained cells were budget-limited; comparing them to random-init cells trained for 360–564M tokens is not matched.
10. **"CoT shortfalls are retrieval, not composition"** rests on teacher-forced per-step reliability ≥0.999. Teacher forcing supplies the previous state, so it does not test retrieval; the inference needs a retrieval probe (e.g., accuracy vs position of x_i) or the CoT-echo contrast as the only evidence.

---

## 3. What the data can still support (candidate reframe)

A defensible paper after the audit:

> **On the word problem of A5, single-pass capability follows k*(L) ≈ 2^(a+bL) over the trainable depth range, with b ≈ 0.35 (L2–8) falling to ≈0.25 (L8–20); the intercept, not the slope, tracks the group; width and head count do not move it beyond seed noise; weight-shared loops do not substitute for untied depth at matched steps; one middle layer of a 16-layer model is an accidental repeatable operator; and pretraining *hurts* at matched tokens on this task.**

That is a much smaller paper than the current thesis, but it is not in 2609.33134, and items 2–4 are genuinely unclaimed. Whether it is worth the remaining GPU budget is the decision to make after the literature matrix lands.

---

## 4. Open questions for the literature pass

- Does 2609.33134 already vary width, heads, S4/PSL, loops, stitching, or pretrained-vs-random? (Current read: no width/heads, no S4/PSL, no loops/stitching, no random-init control; it does use Qwen3 open-weight models on the same task.)
- Does Li et al. 2024 already plot no-CoT accuracy vs depth? If yes, B-C2's empirical core is a replication at a different scale.
- Does Deng et al. 2024 claim full internalisation, and on what task? If arithmetic only, the A5 collapse is a genuine boundary result.
- Do Saunshi/Geiping/McLeish already establish loop-vs-depth equivalence or test-time recurrence scaling? If yes, B-C3's negative result is a qualification, not a discovery.
- Does Sun et al. "Transformer Layers as Painters" already report middle-layer repetition at inference? If yes, the stitching exception is a replication.
- Is there prior evidence that pretraining hurts on synthetic algorithmic tasks, and what controls are standard?
