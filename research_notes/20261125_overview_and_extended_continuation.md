# Strand B overview and extended continuation (2026-11-25)

Scope: Strand B of `research_notes/research_proposal.md` (activation vs. computation), experiment B1 and its add-ons. Detailed Stage-1 tables: `research_notes/b1_stage1_results.md`.

---

## 1. Background

**Question.** Is chain of thought (CoT) a crutch that better training could remove (H_A, *activation*: the right weights answer directly), or does it add computation that a fixed-depth model cannot supply (H_C, *computation*: T reasoning tokens give ~T × depth serial steps)?

**Why synthetic tasks.** On natural tasks, "weights exist that answer this" is always true and unfalsifiable. The testable form is class-level: one set of weights, held-out instances, a controlled serial depth. Two tasks with identical format and vocabulary:

| Task | Problem | Complexity | Serial structure |
|---|---|---|---|
| T1 | A5 word problem: product of k elements of the alternating group A5 (60 elements) | NC¹-complete (Barrington) | Non-solvable group. No constant-depth shortcut unless TC⁰ = NC¹ |
| T2 | Z60 word problem: sum of k elements mod 60 | TC⁰ | Abelian. Constant-depth shortcut exists (counting) |

T2 is the learnability control. If direct answering fails on both, the failure is training, not expressivity.

**Metric.** k\* = largest k with accuracy ≥ 0.9 at every evaluated k' ≤ k, on 512 fresh samples per k. Cap 128; k\* = 128 is censored.

**Arms.**
- D: direct answer.
- F: filler tokens, as many positions as CoT, no state written.
- CoT: running state written after each step.
- CoT-echo: input echoed before each state, which removes long-range retrieval.
- D-int: CoT model whose steps are progressively removed until it answers directly (Deng et al. 2024).

**Setup.** From-scratch decoder transformers, d = 128, 2 heads, RoPE and NoPE, length curriculum, plateau-based stopping, 3 seeds. torch/MPS on one M4 Pro.

---

## 2. Results so far

### 2.1 Stage 1 (168 cells, complete)

| | A5 (T1) | Z60 (T2) |
|---|---|---|
| D, median k\* at L2/L4/L6/L8 | 4 / 6–8 / 16 / 24 | 64–128 at every depth |
| F | ≤ D (max 16) | ≈ D or below |
| CoT arm | 128 (cap) in all 18 cells | 128 except 2 RoPE cells |

- T1 direct is bounded (max 24 over 48 cells) and grows with depth: median log₂ k\* ≈ 2 + 0.43 (L − 2).
- T2 direct succeeds at the same depths, so the T1 bound is not a learnability artefact.
- Filler does not help, so the gain is not extra positions.
- CoT removes the bound: ≥ 5.3× direct k\* (a lower bound, censored).
- CoT shortfalls (13/72 format-cells) are free-generation retrieval failures. Per-step reliability is ≥ 0.999 everywhere.

### 2.2 D-int (18 cells, complete)

| Pos | L4 | L6 | L8 |
|---|---|---|---|
| RoPE | 4 / 8 / 4 | 4 / 6 / 4 | 6 / 4 / 8 |
| NoPE | 3 / 4 / 6 | 6 / 6 / 4 | 8 / 6 / 6 |

Starting from a CoT model that solves k = 128, removing the written steps collapses it to k\* 3–8, at or below plain D. On the B-C1 decision rule, max(D, D-int) ≤ 24 against the threshold 0.8 × 128 ≈ 102 at every depth: **H_A fails on T1** for this model scale and recipe.

### 2.3 Size sweep (seed 0 complete; 4 replicates queued)

A5 direct, k\* (NoPE / RoPE):

| | d64 | d128 | d256 |
|---|---|---|---|
| L4 | 6 / 6 | Stage 1: 6–8 | 6 / 8 |
| L8 | 16 / 32 | Stage 1: 24 (s0/s1/s2 24/8/24 RoPE) | – / 32 |
| L10 | | 32 / 48 | |
| L12 | | 32 / 32 | |
| L16 | | 64 / 64 | |

- **Width does not help.** 4× width (all of residual, attention and MLP) leaves k\* flat at L4 and L8, on one seed.
- **Depth helps, but slower than extrapolated.** Predictions from Stage 1 were ~42 / ~80 / ≥ 128 at L10 / L12 / L16. Observed: 32–48 / 32 / 64. Beyond L8, log₂ k\* rises ~0.25 per layer. Extrapolated, k = 128 needs ≳ 20 layers at d128.
- **Bounds.** For k ≤ 64, the smallest successful model gives min size ≤ L16 d128 (~3.2M parameters). For k = 128 no upper bound exists yet. Experiments can only lower that bound; a lower bound needs theory (conditional: if TC⁰ ≠ NC¹, no fixed depth works for all k).

### 2.4 Running and queued

| Run | Question | Cells | ETA |
|---|---|---|---|
| Head ablation (`b1_heads`) | At fixed residual and MLP width, do more heads help? h4x64 and h8x64 (wider attention), h8x16 (more heads, same parameters), L8 | 18 | Thu 26 Nov, midday to afternoon |
| B-loop (`b1_loop`) | Can depth come from looping one shared block (1/8–1/16 of the block weights)? Does adding loops at test time raise k\*? | 15 | Fri 27 Nov, evening to Sat 28 Nov, early morning |
| Size replicates | L12 and L16 RoPE, seeds 1–2 | 4 | Sat 28 Nov, morning |

---

## 3. Where the message points

1. **On serial tasks, CoT is computation, not a training crutch.** Direct answering is bounded by depth, not by width or training method (D, F and D-int all fail at about the same k). The same models solve the parallel control task. This is H_C on B-C1, so far.

2. **"A small enough model can do it without reasoning, past a size threshold" is true, but the threshold is a depth, and it moves with problem size.** For a fixed k there is a finite depth that works (log-depth constructions exist). That depth grows with k, so no fixed model covers all k. CoT covers all k at fixed weights, because its compute grows with the input. The precise statement is a trade-off curve: **parameters (depth) vs. CoT length vs. k**, which we can measure.

3. **What looping adds.** Looping trades weights for compute, not compute for nothing: FLOPs per token still scale with effective depth. If B-loop matches untied models at 1/8–1/16 of the weights, the "small reasoning core" picture holds for the *weights*, while the *compute* requirement is unchanged. That sets up a three-way comparison:

   | | Weights | Compute grows with k |
   |---|---|---|
   | Direct (untied) | Grow with depth | No, so bounded |
   | Looped | Constant | Only if the loop count grows with k |
   | CoT | Constant | Yes, via tokens |

   The test-time loop eval asks whether latent compute can be scaled after training the way CoT can.

4. **Link to the joint thesis (§1.2, §6).** B-C1 = C plus H_bridge gives "reasoning tokens are real computation, and they do not produce coverage". Strand B delivers the first half.

**Claims the data does not support** (from the 25 Nov discussion):
- "Anything a large model can do, a small fine-tuned model can learn." On T1, small models do not reach it under any of four training methods, and D-int, the most direct test of "train it into the weights", is the worst.
- "CoT working shows models are under-trained." Width, recipe and internalisation do not close the gap. Depth or tokens do.
- Extrapolation. Everything so far is in-distribution. B3 is the extrapolation test; B-loop's test-time loop scaling is a first, partial probe.

---

## 4. What is open

**To close B-C1 on T1/T2:**
- Uncensored CoT k\*: the cap of 128 makes all CoT/direct ratios lower bounds.
- Replication of the width conclusion (one seed outside the head ablation).
- Depth frontier past L16: the smallest direct model that solves k = 128 is unknown.
- D-int robustness: one recipe at small scale. Deng et al. report gains at GPT-2 scale.
- FLOPs trade-off curve and minimum-size frontier fit (after the queue finishes).
- T2 D-int: not run. It's the control showing D-int can work where a shortcut exists.

**Rest of Strand B (not started):**
- B2 mechanism: corruption-following, foreign traces, probes and steering vectors on frozen CoT models.
- B3 extrapolation: T3/T4 at novelty levels N1–N4, plus the open-weight check.
- T3, T4 and the W-TTC arm (per-instance test-time training, FLOP-matched).
- Full sweep: k up to ~1,000, depth 1–12, width at matched parameters, one cell at ~400M.

**Housekeeping:** nothing is committed. Results doc and §5.6 still need the D-int and size-sweep results.

---

## 5. With more compute: what would strengthen the message

Ordered by value per GPU-hour.

1. **Raise the cap to k = 256–512 for CoT and the best direct models.** This removes censoring, so the CoT/direct ratio becomes a measured number. CoT-echo at k = 256 is 771 tokens per sequence. Roughly 2–4× the Stage-1 per-cell cost on the CoT arm.
2. **Direct frontier to k = 128.** Depth L20/L24/L32 untied at d128, 3 seeds. That gives a real minimum-depth X(k) for every k ≤ 128 and a fitted slope. With B-loop, the curve becomes "depth needed vs. k", measured two ways.
3. **Replication.** Seeds 1–2 for the dropped width and NoPE cells (~19 h). Upgrades "width doesn't matter" from suggestive to established.
4. **Scale check.** One T1 direct cell and one D-int cell at 50–400M parameters (GPT-2-scale, Deng et al. recipe). This answers the main reviewer objection: "small models just can't internalise".
5. **Adaptive-depth looping.** Train with loops proportional to log k, or with a halting head (Universal Transformer / PonderNet style), and test whether latent compute matches CoT at all k. This is the strongest test of whether latent compute can replace written tokens.
6. **Matched-FLOPs comparison.** For each k, the FLOPs of the cheapest successful direct, looped and CoT model. That's the headline plot.
7. **T3/T4 and B3** (extrapolation). Needed for the "computation, but not new strategies" reading in §6.
8. **Open-weight replication.** Thinking vs. no-thinking toggles on fresh A5/Z60 instances with Tier O models; looping middle layers of a pretrained model (the skill-shift question belongs here, not at our scale).
9. **The second machine.** Running seeds in parallel on md1-mbp roughly halves wall-clock for items 1–3.

---

## 6. Literature behind the design

*† = verify before citing.*

**Expressivity and complexity of transformers (why A5 vs. Z60, why depth)**
- Barrington 1989. Bounded-width branching programs. The A5 word problem is NC¹-complete.
- Merrill & Sabharwal 2023. The parallelism tradeoff: fixed-depth log-precision transformers are in TC⁰.
- Merrill & Sabharwal 2024. The expressive power of transformers with chain of thought: CoT length raises the class.
- Feng et al. 2023. Towards revealing the mystery behind chain of thought.
- Li, Liu, Zhou & Ma 2024. CoT empowers transformers to solve inherently serial problems.
- Liu et al. 2023. Transformers learn shortcuts to automata: log-depth solutions for group word problems, constant depth for solvable groups.
- Sanford, Hsu & Telgarsky 2023/2024. Representational strengths and limitations; transformers, parallel computation and logarithmic depth.
- Chen, Peng & Wu 2024. Theoretical limitations of multi-layer transformers.
- Merrill, Petty & Sabharwal 2024. The illusion of state in state-space models (A5/S5 as the benchmark for state tracking).

**CoT as computation vs. steering (arm design)**
- Pfau, Merrill & Bowman 2024. Let's think dot by dot: filler tokens. Basis for arm F.
- Deng et al. 2023; Deng, Choi & Shieber 2024. Implicit CoT; stepwise internalisation. Basis for arm D-int.
- Hao et al. 2024. Coconut: reasoning in continuous latent space.
- Lanham et al. 2023. Measuring faithfulness in CoT. Basis for B2 interventions.
- Yue et al. 2025. Does RL really incentivise reasoning capacity? (Motivates B3.)

**Looping and latent depth (B-loop)**
- Dehghani et al. 2019. Universal Transformers.
- Giannou et al. 2023. Looped transformers as programmable computers.
- Yang et al. 2023. Looped transformers are better at learning learning algorithms (input injection).
- Fan et al. 2024. Looped transformers for length generalisation.
- Saunshi et al. 2025. Reasoning with latent thoughts: looped models match deep ones on reasoning, not on memorisation (why knowledge is out of scope).
- Geiping et al. 2025. Scaling test-time compute with latent reasoning: a recurrent-depth approach (random loop count training).

**Positional encoding and length (nuisance factors)**
- Su et al. 2021. RoPE.
- Kazemnejad et al. 2023. The impact of positional encoding on length generalisation (NoPE).

**Test-time compute trade-offs (FLOPs curve)**
- Snell et al. 2024. Scaling LLM test-time compute optimally can be more effective than scaling parameters.

---

## 7. Addendum, 26 Nov 2026

This file is a snapshot as of 25 Nov. The current state is in `research_proposal.md` (direction) and `20261126_monad_continuation_doc.md` (results and framing). This addendum records what changed.

**New result: head ablation** (L8, d128, A5 direct, 15 of 18 cells). Under RoPE, more heads raise k\* from a median of 24 to 32–48. The parameter-matched 8×16 control does as well as 8×64, so the gain follows head count, not attention parameters. Under NoPE there is no effect. Two consequences follow. The d256 result at L8 (k\* 32, 4 heads) may be a heads effect, not a width effect. And §3 point 1 should read "bounded by depth; width and attention parameters have no effect; head count gives a small, RoPE-dependent gain".

**Correction on scale.** The B1 models are 0.4–3.2M parameters (L8 d128 = 1.6M; L16 d128 = 3.2M), not "≤ 50M" as the design tier states. "H_A rejected" holds only at this scale. D and D-int at 50–400M (item 4 in §5) move from "strengthens the message" to **required before publication**: if internalisation succeeds at GPT-2 scale, as in Deng et al., the headline changes from necessity to scale-dependence.