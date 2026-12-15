# Strand B — literature coverage matrix


> **Superseded on B-C2 (depth law, width), B-C3 (stitching, loops) and the scoop ranking by `04_reconciliation_and_plan.md`.** The [A]/[T] source list and the reviewer objections remain valid.

Verification key:
- **[A]** abstract/body opened and read in this audit.
- **[T]** title + arXiv ID verified in an arXiv listing/query, abstract not yet read. Treat as "must read before submission", not as a settled claim.
- **[?]** cited by the repo but attribution not verified.

Status: **COVERED** (the claim is already published), **PARTIAL** (adjacent result, the specific claim is a qualification/replication), **CONTRADICTED** (published evidence points the other way), **OPEN** (no prior work found; still needs a control).

---

## 1. Claim-by-claim

| Strand B claim | Closest prior work | Status | What is left / what to do |
|---|---|---|---|
| **B-C1** Direct answering on A5 is bounded by depth; CoT removes the bound; filler and internalisation do not. | He et al., *Ceiling of a Task*, arXiv:2609.33134 **[A]** — same task (A5, Z60, A4×Z5, S5), same metric (tracked prefix t* = largest t with per-position accuracy ≥0.9 = your k*), chain-trained models 1.0 at every n to 128 and 0.0148–0.0188 (chance 1/60) after erasing; chainless collapse at n=16 (L2), n=64 (L4). Li et al., arXiv:2402.12875 **[A]** — S5 permutation composition, depths 1–12, lengths 3–36, no-CoT ≈20% (chance), CoT 100%. | **COVERED** | Do not present as a discovery. Cite as replication at d=128 / L2–8 / A5 and move the contribution elsewhere. |
| **B-C2 (depth law)** log2 k* = a + bL; slope excludes 0 on A5 and PSL(2,7). | Merrill & Sabharwal, *A Little Depth Goes a Long Way*, arXiv:2503.03961 **[A]** — depth Θ(log n) expresses regular languages and graph connectivity; "depth scaling is more efficient than scaling width or chain-of-thought steps"; empirical depth requirements match theory on regular languages. 2609.33134 **[A]** — qualitative: "tracked prefix t* levels off at a value set by L"; no fit. Li et al. **[A]** — accuracy heatmaps by length × depth; no law. | **PARTIAL** | The *qualitative* depth-length relation is established. A fitted slope on group word problems is a narrow, real increment — but only if the L24 collapse is handled. Note 2503.03961 already argues depth is the efficient axis. |
| **B-C2 (width invariance)** Width and parameter count do not matter; heads give a small parameter-independent gain. | 2503.03961 **[A]** — argues depth is more efficient than width or CoT, but does not establish width *invariance* at fixed depth. 2503.01805 *Depth-Width tradeoffs in Algorithmic Reasoning of Graph Tasks with Transformers* **[T]** — direct title-level match. Your own F2: RoPE c=+0.257 [0.112,0.401] (fails the pre-registered rule); NoPE c=0.000; raw cells 6/6/8 and 32/24/32; seed spread 6–16. | **CONTRADICTED by your own data / PARTIAL in literature** | This is currently an underpowered null presented as an invariance. Either run ≥3 seeds per (L,d) with a pre-registered minimum detectable effect, or drop the width claim. The heads result (2 heads is the outlier; 4/8 heads tie) is not in the literature I found — keep as a small RoPE-only observation. |
| **B-C2 (group ladder)** S4 is unbounded above some L≤8 (solvable shortcut); A5 bounded; PSL(2,7) has A5's slope. | No prior S4/PSL(2,7) ladder found. 2609.33134 uses A5, Z60, A4×Z5, S5, parity **[A]**. Merrill/Petty/Sabharwal, *Illusion of State*, arXiv:2404.08819 **[A]** — permutation composition as the canonical state-tracking task SSMs cannot do. | **OPEN, but your data contradict the prediction** | S4 d128: L2 4, L4 8, L8 24, L16 32 (all plateau); A5 L16 64. The solvable group is *harder*. PSL slope 0.265 vs A5 0.178, 90% CIs disjoint. This is a genuine anomaly and a better paper than the confirmation you planned: **the intercept tracks learnability, not the complexity class; the slope is PE-dependent.** |
| **B-C3 (fungibility)** Loops, repeated layers and untied depth are the same serial resource. | Saunshi et al., *Reasoning with Latent Thoughts*, arXiv:2502.17416 **[A]** — "a k-layer transformer looped L times nearly matches a kL-layer non-looped model" on addition, p-hop induction, math; T loops simulate T CoT steps. 2609.33134 **[A]**, Remark B.5 — a *constant* number of latent steps is a pipeline and is bounded by the ceiling; iterating a block of constant depth at test time cannot exceed the ceiling. McLeish et al., arXiv:2511.07384 **[A]** — retrofitting pretrained models to depth-recurrence beats post-training the non-recurrent model at equal compute. 2609.33144, 2604.07822, 2608.11233, 2607.13491 **[T]** — 2026 looped length-generalization cluster. | **COVERED as a question; your negative result is a boundary case** | Saunshi establishes looped≈untied on *iterative* tasks. Your A5 result (looped ≪ untied) is a qualification: weight-sharing does not substitute for depth on NC1-complete composition. That is publishable **only** with a parameter/token-matched control. And 2609's theorem means a fixed test-time loop multiplier cannot show reach; only loop-count ∝ k can. |
| **B-C3 (stitching)** Repetition is destructive except one middle layer in L16 RoPE, which is a repeatable operator (+15–20% k). | Sun et al., *Transformer Layers as Painters*, arXiv:2407.09298 **[A]** — middle layers "surprising uniformity"; robustness to skipping, reordering, parallel layers. 2608.11233 / 2609.33144 **[T]** — retrofitted recurrence and looped length generalization. | **PARTIAL / thin** | The specific layer-12 repeat is not in the abstract of Sun et al., so it may be new. But it is one model, one seed, selected from 88 schedules. Replicate on s1/s2 and L10/L12 or drop it. |
| **B-C4 (pretraining)** Pretraining does not change B-C1/B-C2 up to 1.7B. | Zhang, Neubig, Yue et al., arXiv:2512.07783 **[A]** — RL gains require pretraining headroom; pretraining supplies the foothold. Nikankin et al., *Algorithmic Capabilities of Random Transformers*, arXiv:2410.04368 **[A]** — randomly initialised transformers with only embeddings trained already implement algorithms, so random init is a strong baseline, not a blank slate. | **CONTRADICTED in your data, and literature says pretraining matters** | Your random-init Qwen3-0.6B reaches 64 / ≥128 vs pretrained 16 / 32. Either this is a control failure (LR, token budget, warmup, frozen embeddings) or it is your most interesting result. Right now it reads as a failed manipulation check. |
| **B-C4 (panel ordering)** SmolLM2 ≥ Qwen pair > Llama, ordered by depth. | No prior depth-ordering study on this task found. 2609.33134 runs Qwen3 4B–32B in natural language **[A]** (different protocol). | **FALSIFIED by your data** | At ~250–270M tokens: Llama 24 > Qwen 16 = Qwen1.7 16 > SmolLM 12. Exact reverse. Remove the prediction or report it as disconfirmed. |
| **B-C5 (mechanism)** CoT computes on the written state, not steering. | 2609.33134 **[A]** proves Necessity/Locality and runs erasing, truncation, token/sentence shuffle, on A5 and on MATH-500/AIME. Lanham et al. arXiv:2307.13702 **[T]**. | **COVERED** | B4 as designed is a replication. The only new angle: corruption-following *below vs above* k*(direct), i.e., a phase transition at the ceiling. |
| **B-C6 (extrapolation / class transfer)** CoT has no advantage on unseen strategies; the per-step operation transfers across complexity class (T6). | Yuan et al., arXiv:2509.25123 **[A]** — RL learns unseen f(g(x)) compositions and transfers; next-token training does not. No paper found doing *solvable→non-solvable group transfer with a shared per-step operation*. | **OPEN** | This is the best remaining novelty. Run T6 before spending on anything else. It is also the claim that connects to the joint proposal's "reach" story. |
| **D-int** Internalisation collapses to k*=3–8, below direct. | Deng, Choi, Shieber, arXiv:2405.14838 **[A]** — GPT-2 Small solves 9×9 multiplication at 0.99 without steps (vs 0.00 no-CoT); GSM8K recovers 0.30/0.41 (GPT-2 Small), 0.51/0.68 (Mistral 7B) — i.e. **73–75% of CoT, not full**; 11×11 fails to internalise fully. Deng et al. 2023, arXiv:2311.01460 **[T]**; CODI/SIM-CoT arXiv:2509.20317 **[T]**. | **PARTIAL** | Deng's own data already show internalisation degrading with problem size, and never fully matching CoT on GSM8K. Your A5 collapse is a sharper case but not a new phenomenon. Reframe: "internalisation has a capacity ceiling; on an NC1-complete task it falls below direct training", and cite Deng's 11×11 failure. |
| **Filler** Filler never helps (F ≤ D). | 2609.33134 **[A]** — theorem: erasing to filler returns accuracy to the ceiling; on A5 the measured 0.0148–0.0188 vs 1/60. Pfau et al. arXiv:2404.15758 **[T]**; Goyal et al. arXiv:2310.02226 **[T]**; 2505.21024 *Pause Tokens Strictly Increase the Expressivity of Constant-Depth Transformers* **[T]**; 2607.03502 *Reading Between the Dots* **[T]**; a Nov 2026 LessWrong replication reports filler helping multi-hop in frontier models **[T]**. | **COVERED for A5; the general claim "never helps" is CONTRADICTED** | Say "on A5, filler is at chance, as the ceiling theorem predicts." Do not say filler never helps anywhere. |
| **CoT can be worse than direct on Z60** | "CoT can hurt / thinkers underperform" literature, e.g. Lyu et al. arXiv:2410.21333 **[?]**; Kazemnejad et al. arXiv:2305.19466 **[T]** on PE and length generalization with scratchpads. | **PARTIAL** | Your Z60 L4 RoPE numbers (direct 96/128/128, CoT 16/32/32, echo 128/16/128) are a clean instance. Frame as "CoT displaces a learnable TC0 shortcut", which is theory-consistent (Z60 is in TC0; A5 is NC1-complete). |

---

## 2. The four results that survive (with the control each needs)

1. **The slope, not the intercept.** A5/S4/PSL all fit log2 k* ≈ a+bL with b≈0.17–0.27; the intercept orders the groups (A5 > PSL > S4) and does *not* follow the solvable/non-solvable line. Prior work has the qualitative relation; nobody has this group comparison. Needs: a valid fit (exclude or model the L24 collapse), ≥2 seeds per group at L16, and a stated PE split.
2. **Loops do not substitute for depth on NC1-complete composition.** Saunshi shows the opposite on iterative tasks. That contrast is a real, citable boundary. Needs: parameter-matched untied control and matched FLOPs; otherwise a reviewer says the looped model was simply smaller.
3. **Random init beats pretrained on this task.** If it survives matched tokens (0.3–0.6B), LR sweep, warmup, and a frozen-embedding control, it is a strong negative result about pretraining for algorithmic tasks. Right now it is a confound.
4. **Complexity-class transfer (T6).** Train on solvable subgroups of S7 (Z12, S4, AGL(1,7)), test on A5 and PSL(2,7) with the same permutation encoding. No prior work found. This is the only claim that is both open and cheap relative to the rest.

Everything else in Strand B is either published (B-C1, the theory, filler, the mechanism) or contradicted by the repo's own numbers (pretraining, panel ordering, width, S4).

---

## 3. What a hostile reviewer will say, in order

1. "This is He et al. 2026 on A5 with a different width, plus Li et al. 2024 on S5. What is new?"
2. "Your depth law is a line through L24=24 after L20=96. Show the L24 cells or drop the fit."
3. "Your width coefficient is significant and excludes zero, which is the opposite of your decision rule; and your seed spread is larger than the effect."
4. "Your random-init control beats your pretrained models by 4–8×. That is not 'pretraining doesn't matter'; that is a broken fine-tuning protocol or a major finding. Which?"
5. "S4 is solvable and yet harder than A5. Your complexity story predicts the opposite. Either the shortcut is not learnable at this scale (then say learnability, not class) or the task encoding differs."
6. "Loop models have 1/8 the unique parameters. Of course they lose. Where is the parameter-matched untied control?"
7. "Your stitching exception is selected from 88 schedules on one seed."
8. "Filler helping some tasks is published (2026). Your claim is task-specific; say so."

---

## 4. Discovery list — 2026 papers that hit the same claims

**[T] = title/ID verified in an arXiv listing; read before submission.**

| ID | Title | Hits | Threat |
|---|---|---|---|
| 2609.33134 | Ceiling of a Task: When Can a Transformer Succeed Without Its Chain of Thought? | B-C1, theory, metric, filler, Qwen3 | **Fatal if uncited** |
| 2608.09942 | When Chain-of-Thought Helps and When It Hurts: An Empirical Investigation of the Serial-Depth Bottleneck in LLMs (23 Jun 2026) | B-C1/C2 empirical framing | **HIGH** |
| 2603.09786 | Quantifying the Necessity of Chain of Thought through Opaque Serial Depth (10 Mar 2026) | depth-necessity metric | **HIGH** |
| 2611.17495 | An Operationalization of Opaque Serial Depth (12 Nov 2026) | the exact "serial depth" construct | **HIGH** |
| 2503.03961 | A Little Depth Goes a Long Way (Merrill & Sabharwal) | depth vs width vs CoT; empirical depth requirement | **HIGH** |
| 2402.12875 | Chain of Thought Empowers Transformers to Solve Inherently Serial Problems | S5 depth×length experiment | **HIGH** |
| 2511.07378 | Transformers Provably Learn CoT Reasoning with Length Generalization (NeurIPS 2025) | NC1 learnability + length generalization theory | **MED–HIGH** |
| 2609.33144 | Beyond the Training Horizon: Mechanisms and Limits of Length Generalization in Looped Transformers | B-C3, stitching | **HIGH** |
| 2604.07822 | Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers | B-C3 | **HIGH** |
| 2608.11233 | Retrofitting Recurrent Depth into a Pretrained Language Model | P-loop, stitching | **HIGH** |
| 2511.07384 | Teaching Pretrained LMs to Think Deeper with Retrofitted Recurrence (McLeish et al.) | P-loop | **HIGH** |
| 2607.13491 | DeepLoop: Depth Scaling for Looped Transformers | B-C3 | MED |
| 2503.01805 | Depth-Width tradeoffs in Algorithmic Reasoning of Graph Tasks with Transformers | width claim | MED |
| 2505.21024 | Pause Tokens Strictly Increase the Expressivity of Constant-Depth Transformers | filler/pause "never helps" | MED |
| 2607.03502 | Reading Between the Dots: Decoding Hidden Computation across Filler Tokens | filler | MED |
| 2410.04368 | Algorithmic Capabilities of Random Transformers | random-init control | MED |
| 2305.19466 | The Impact of Positional Encoding on Length Generalization in Transformers | RoPE/NoPE split | MED |
| 2412.05562 | Modern Hopfield Networks Require CoT to Solve NC1-Hard Problems | theory framing | MED |
| 2502.02393 | Lower Bounds for CoT Reasoning in Hard-Attention Transformers | theory framing | LOW–MED |
| 2608.11716 | Chain-of-Thought Shows the Path to a Tree: Realizing Branching Complexity | theory framing | LOW–MED |

**Bottom line:** there are at least **three independent 2026 papers** on "serial depth" as a measurable construct (2608.09942, 2603.09786, 2611.17495) plus 2609.33134. This is no longer a gap in the literature; it is a subfield. A paper framed as "we discover that depth bounds single-pass serial reasoning" cannot survive. A paper framed as "a group ladder, a width/head decomposition, and a loop-vs-depth boundary" can.
