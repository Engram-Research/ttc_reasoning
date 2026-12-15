# Can Weights Replace the Loop? Depth, Shape and the Substitution of Test-Time Computation on Serial Tasks

*Strand B protocol and pre-registration · 26 November 2026 · companion to `research_proposal.md`, which covers the joint thesis, Strand A and the bridge*

## Abstract

Reasoning tokens let a transformer perform more serial computation than one forward pass allows. Whether that computation could instead be put into the weights is the question of this strand. Two hypotheses compete:

- **H_A (activation):** chain-of-thought (CoT) only elicits capability that suitably trained weights already have.
- **H_C (computation):** CoT supplies serial steps that no bounded-depth model can perform.

We test them on word problems over finite groups. These tasks have known circuit complexity, a fixed answer format and unlimited fresh data. A ladder of four groups separates the complexity classes, from the abelian Z60 through the solvable S4 to the non-solvable A5 and PSL(2,7). A permutation-encoded variant allows training on one class and testing on another.

Every arm is trained under one protocol to a confirmed plateau, so a ceiling reflects capacity and not budget. The arms are:

- direct answering (D);
- stepwise internalisation of CoT (D-int);
- filler tokens (F);
- CoT;
- weight-shared loops;
- post-training layer repetition.

Model shape is varied independently along five axes: depth, width, head count, weight sharing and layer order. Three scales are used:

- small models trained from scratch (0.2–6M parameters);
- 50–60M models trained from scratch;
- a pretrained panel of 0.36–1.7B parameters, chosen for vanilla dense architecture and contrasting depth, each paired with a randomly initialised copy of the same architecture.

Results to date, at small scale:

- **Direct answering on A5 is bounded by depth.** Width, parameter count and training effort do not change it.
- **CoT removes the bound.**
- **Internalisation does not restore it.**
- **The number of attention heads gives a modest gain** that attention parameter count does not.
- **Post-training layer repetition is usually destructive**, but one layer of a deep model acts as a repeatable step.

This strand provides the mechanism behind the joint proposal's bridge hypothesis H_reach, and the architectural predictors used in its experiment A6.

---

## 1. Question and thesis

What does a reasoning token buy that a weight change cannot, and which property of a model sets the limit of a single pass?

The theory is settled at the level of complexity classes:

- fixed-depth, log-precision transformers lie in TC⁰;
- the word problem of any non-solvable finite group is NC¹-complete;
- CoT with polynomially many steps reaches P.

Theory does not settle four questions about *trained* models:

1. **Is the bound reached?** Do trained models hit the bound that theory predicts, or fail earlier for reasons of learnability?
2. **Which architectural quantity governs the limit?** Candidates are depth, width, head count and parameter count.
3. **Are all forms of serial computation the same resource?** That is, untied layers, loops through shared weights, repeated layers and tokens.
4. **Does pretraining change any of this?** Pretraining is where the activation hypothesis has its strongest support.

**Thesis.** Serial capability in one pass is set by depth, and grows with depth as a lawful function. Reasoning tokens, loops and repeated layers are alternative sources of the same serial computation. Weights are needed only to implement the step. Pretraining does not change this at about 1B parameters.

Each part of the thesis has its own experiment and decision rule (§7). The strongest outcome, all parts confirmed, implies that a model specialised for reasoning should be narrow, with serial computation supplied on demand.

**Relation to the joint proposal.** The joint proposal's bridge argues that test-time compute is a *rate* parameter for defects found by comparison and a *reach* parameter for defects that need composition. The reach half rests on this strand. A defect that can only be recognised by composing more steps than one forward pass supports has a detection probability of effectively zero at fixed depth, and only extra serial computation makes it positive. This strand also supplies the two predictors, depth and head count, that experiment A6 tests on agents. The two strands' verdicts are independent of each other.

---

## 2. Background

**Expressivity.**
- Fixed-depth transformers lie in TC⁰. CoT with poly(n) steps reaches P (Merrill & Sabharwal; Feng et al. 2023; Li, Liu, Zhou & Ma 2024).
- The word problem of any non-solvable finite group is NC¹-complete (Barrington 1989). Solvable groups have word problems in ACC⁰ (Barrington & Thérien 1988).
- A5 vs. Z60 isolates serial composition at a fixed answer format (Merrill, Petty & Sabharwal).
- Shallow transformers solve automata through log-depth shortcuts. For solvable automata the shortcuts can have constant depth, but they generalise poorly beyond the training length (Liu et al. 2023).
- CoT can be internalised stepwise (Deng et al. 2024).
- Filler tokens add forward passes without feedback (Pfau et al. 2024).
- Latent two-hop composition fails for separately learned facts (Balesni et al.).
- Corrupting a CoT tests whether the model uses it causally (Lanham et al. 2023).

**The activation view and its support.** RL studies suggest that RL selects reasoning capability rather than creating it (Yue et al.; Venhoff et al.). This is contested (Yuan et al.; Zhang et al.). "Base models already know how to reason" is H_A in its natural form, and it is the prior that the pretrained vs. random-initialisation comparison (B3) tests against. Whether RL creates capability is itself out of scope.

**Shape, loops and layer reuse.**
- Language-modelling loss is nearly insensitive to aspect ratio (Kaplan et al. 2020). Deep-and-thin shapes are nevertheless preferred at sub-billion scale (Liu et al. 2024, MobileLLM†).
- Looped transformers match untied ones on reasoning but not on knowledge capacity (Saunshi et al. 2025†). They learn iterative algorithms well (Yang et al. 2023†) and scale test-time compute through recurrence (Geiping et al. 2025†). They can be retrofitted into pretrained models (McLeish et al. 2025†).
- Middle layers of pretrained models tolerate reordering and repetition better than early ones (Sun et al. 2024†).
- Depth up-scaling by duplicating layers works after continued training (Kim et al. 2023, SOLAR†).

**Gap.** No study has varied depth, width, head count, weight sharing, layer order and pretraining independently on the same serial task with plateau-confirmed ceilings. None asks whether loops and repeated layers are the same computation as untied depth. And no study tests internalisation and the activation hypothesis on a pretrained model against a randomly initialised copy of the same architecture.

---

## 3. Hypotheses and claims

**H_A (activation):** for a task class, the benefit of CoT can be matched by a class-level change to weights or activations, fixed before test time, with an immediate answer. **H_C (computation):** T reasoning tokens supply about T × depth serial operations. For tasks whose serial depth exceeds one pass, no bounded-depth weight change matches CoT.

"Weights exist that answer this instance" is always true, so it is not tested. The testable form is *class-level* substitution on held-out instances. Per-instance weight updates (test-time training) are themselves test-time compute, and are compared with CoT at matched FLOPs.

| Claim | Statement | Manipulated | Held fixed | Exp. |
|---|---|---|---|---|
| **B-C1** Substitutability (H_A's position) | A class-level weight change with direct answers matches CoT in-distribution | Arm (D, D-int, F, CoT), each separately trained | Task, shape, protocol | B1 |
| **B-C2** Shape | Direct capability on serial tasks is set by depth. Width and parameter count do not matter, and head count adds a bounded gain that does not depend on parameters. The depth needed grows with problem size as a lawful function X(k), whose form depends on the complexity class and not on the size of the group | Depth, width, head count at fixed attention parameters, aspect ratio at fixed parameters, group | Protocol | B1 |
| **B-C3** Fungibility | Untied layers, weight-shared loops and repeated layers supply the same serial computation. Weights are needed only for the step | Untied vs. looped depth, loop count at test time, gradient path through loops, post-training layer repetition | Task, width, protocol | B2 |
| **B-C4** Pretraining | Pretraining does not change B-C1 or B-C2 at up to ~1.7B parameters | Initialisation (pretrained vs. random) at fixed architecture; depth and width across a pretrained panel | Task, protocol | B3 |
| **B-C5** Mechanism | Where CoT helps, it computes on the written state rather than steering | Interventions on the trace and activations | Weights | B4 |
| **B-C6** Extrapolation | CoT has no advantage over direct answering on strategies never demonstrated in training. The exception is the per-step operation itself, which transfers across complexity class | Novelty level N1–N4; training class vs. test class | Arms | B5 |

**Does looping add computation, or only train faster?** A weight-shared loop gives each shared parameter several gradient contributions per batch. A better looped model could therefore be explained in two ways:

- **Efficiency:** each update carries more information.
- **Computation:** the loops supply serial depth.

Adam normalises gradient magnitude, so the efficiency explanation concerns how much information each update carries, not its size. The protocol separates the explanations by construction:

- **Plateau training.** Every cell trains to a confirmed plateau, so faster learning shows up as fewer steps to plateau and cannot raise a ceiling that depth sets.
- **Truncated gradients.** This arm removes most of the extra gradient while keeping the serial computation.
- **Test-time loops.** Raising the loop count at test time adds computation with no training at all.

§7.2 lists the readings.

---

## 4. Tasks

### 4.1 The group ladder

All group tasks share one format: a word x₁ … x_k of group elements, followed by a separator. The answer is the product x₁ ⋯ x_k as a single token (direct), optionally preceded by the running products s₁ … s_k (CoT).

| ID | Group | Order | Structure | Word problem | Role |
|---|---|---|---|---|---|
| **T2** | Z60 | 60 | abelian | ACC⁰ ⊆ TC⁰ | Learnability control at the same answer-set size as A5 |
| **T1s** | S4 | 24 | solvable, non-abelian (S4 ▷ A4 ▷ V4 ▷ 1) | ACC⁰; constant-depth shortcuts exist | Separates "non-abelian" from "non-solvable" |
| **T1** | A5 | 60 | simple, non-solvable | NC¹-complete | Primary serial task |
| **T1L** | PSL(2,7) | 168 | simple, non-solvable | NC¹-complete | Same class as A5 with a 2.8× larger state: a test of whether width is irrelevant only because the state is small |

**Why these groups.**
- **S4** is the informative middle rung. If direct k\* on S4 grows without bound at some fixed depth, as on Z60, then the learned limit on A5 follows the solvable/non-solvable boundary that theory predicts. If S4 behaves like A5, the limit reflects non-commutativity or learnability, and the complexity framing weakens.
- **PSL(2,7)** keeps the class and enlarges the state. B-C2 predicts the same depth law as A5, shifted by at most a constant. A width effect appearing on PSL(2,7) at d = 64 would mean the width-invariance found on A5 is a property of a 60-element state, not a general result.

**Why not others.**
- **SL(2,5)** (order 120) is non-solvable with a centre of order 2. It adds nothing that A5 lacks.
- **The free group F2** is infinite. Its word problem has an unbounded answer and lies in logspace, so it changes the answer format and the problem at once.

No finite group gives a word problem harder than NC¹. A rung beyond NC¹ would need a P-complete task such as circuit value, which is an extension outside this protocol (§12).

### 4.2 Further tasks

- **T3:** k-hop composition over facts learned from separate documents.
- **T4:** a counterfactual state machine, with rules given in context. It is contamination-free and usable on pretrained models.
- **T5:** a synthetic detection pair, "find the item among N that violates a relation" (parallel) against "find the violation along a chain of length N" (serial). It calibrates A6 of the joint proposal.
- **T6, permutation transfer.** Every element is written as its permutation of 7 points, as 7 tokens, so the per-step operation (composing two permutations) is identical for every subgroup of S7:
  - **training set:** words from solvable subgroups only: Z12, S4 acting on 4 points, and AGL(1,7) = Z7 ⋊ Z6;
  - **test set:** words from A5 (on 5 of the 7 points) and from PSL(2,7) (acting on the 7 points of the Fano plane).

  The test groups require composition with no constant-depth shortcut, which the training groups never required. k ≤ 32, because each element costs 7 tokens.

**Novelty levels**, fixed before any run:

- **N1:** a new instance.
- **N2:** longer than training.
- **N3:** unseen combinations of seen relations.
- **N4:** a strategy absent from all training traces (for example backtracking when every training trace chains forward).
- **N4c:** T6 only. A complexity class absent from training.

N4 and N4c are verifiable only in models trained from scratch.

---

## 5. Models

### 5.1 Tiers

| Tier | Models | Training | Purpose |
|---|---|---|---|
| **X** | Decoder-only, pre-LayerNorm, RoPE or NoPE, GELU MLP. 2–64 effective layers, untied or looped; d ∈ {32, 64, 128, 256}; head count and head width set independently of d. 0.2–6.3M parameters to date | From scratch | All claims at small scale; group ladder; T5, T6 |
| **M** | Same code. Two shapes at about equal parameters: **L32 d384** (≈ 57M) and **L12 d640** (≈ 59M) | From scratch | Width and depth at 10× the Tier X scale; the depth contrast at equal parameters; N4 re-run |
| **P** | Pretrained panel (§5.2), fully fine-tuned | Fine-tune; plus a randomly initialised copy of two configurations | B-C4; stitching and loop retrofit at scale |

### 5.2 The pretrained panel

**Admission conditions:**

- a dense model, not mixture-of-experts;
- full softmax attention in every layer: no linear-attention or state-space layers, no sliding-window layers, no key–value cache shared across layers, no per-layer embeddings or nested sub-models;
- pre-norm RoPE decoders with grouped-query attention and gated MLPs are admitted, since they are the modern vanilla design;
- a tokeniser that can map the group elements (up to 168) to distinct single tokens;
- full fine-tuning with AdamW fits on one GPU.

These conditions are what make a pretrained result relevant to the statement about depth. A hybrid architecture changes what a "layer" computes.

The configurations below were taken from each model's `config.json` on Hugging Face on 26 Nov 2026:

| Model | Layers | d_model | Heads (q/kv) | Params | Role |
|---|---|---|---|---|---|
| **SmolLM2-360M** | 32 | 960 | 15 / 5 | 0.36B | Deep and narrow: deeper than every 1B-class model in the panel, at a fifth of the parameters |
| **Qwen3-0.6B-Base** | 28 | 1024 | 16 / 8 | 0.6B | Primary. Full cell set; random-initialisation control |
| **Qwen3-1.7B-Base** | 28 | 2048 | 16 / 8 | 1.7B | Pairs with Qwen3-0.6B at the same depth, heads and training recipe, with twice the width: a pretrained width test at constant depth |
| **Llama-3.2-1B** | 16 | 2048 | 32 / 8 | 1.24B | Shallow and wide; random-initialisation control |

The panel's predictions under B-C2:

- **The two Qwen3 models match.** k\*(Qwen3-0.6B) ≈ k\*(Qwen3-1.7B).
- **Depth orders the panel.** Both Qwen3 models, at 28 layers, beat Llama-3.2-1B (16 layers) despite its larger parameter count.
- **The deepest model is at least as good.** SmolLM2-360M (32 layers) is ≥ the Qwen pair.

**Optional (if budget allows):** a Pythia pair with known pretraining data and intermediate checkpoints. Pythia-410M and Pythia-1.4B are both 24 layers with 16 heads, at d = 1024 vs. 2048. Their checkpoints would allow the amount of pretraining to be varied as a further axis.

**Excluded, with reasons:**
- **Qwen3.5-0.8B:** 18 of its 24 layers are linear attention (Gated DeltaNet).
- **Gemma 3 1B:** five of every six layers use a 512-token sliding window, with one KV head.
- **Gemma 4 E2B:** a multimodal E-architecture.
- **MoE models:** by condition 1.

A hybrid model could later be added as a deliberate contrast, never as part of the depth statement.

**Engineering for Tier P:**
- The group elements are mapped to existing single tokens of each model's vocabulary, with one separator, so the format is unchanged from Tier X.
- Sequences stay below 1,100 tokens, including uncensored CoT.
- Training uses bf16 with fp32 master weights, AdamW, gradient checkpointing where needed, and one GPU per cell.

---

## 6. Protocol and measurement rules

1. **One training protocol for every arm, tier and group:**
   - online-sampled data;
   - a length curriculum: ×1.5 when accuracy at the current maximum k is ≥ 0.95;
   - constant learning rate after warmup, with two ×0.2 drops on plateau;
   - stop at the maximum k, or on a plateau that survives both drops.

   k\* is reported only for cells that stop at the maximum or on such a plateau. Cells that hit the step budget while still improving are lower bounds and are re-run. Tier P learning rates are searched once per model on the D arm and then fixed.
2. **Fairness.**
   - Equal treatment: every arm has its own hyperparameter search, and training and inference FLOPs are both reported.
   - Positional encoding (RoPE, NoPE) is a factor in Tiers X and M.
   - Single-step accuracy ≥ 99% is a validity control.
3. **Seeds.**
   - Tier X: ≥ 3 seeds.
   - Tier M: 2 seeds.
   - Tier P: 1 seed per cell, plus a second seed on each decisive cell.
4. **CoT formats.**
   - **Primary format:** one running-state token per step, after the full input. In this format, emitting state sᵢ requires retrieving xᵢ from k+1 positions back. That retrieval is a nuisance difficulty, not the composition under test.
   - **CoT-echo:** each input is copied before its state, `… SEP x₁ s₁ … x_k s_k`.

   Both formats are run at depth ≥ 4, and the CoT arm is scored as the better of the two per cell. CoT cells that stop below the cap with teacher-forced per-step reliability ≥ 0.99 are listed separately, as trainability failures.
5. **Censoring.** Caps are set so that no arm is censored at the headline comparison. The Stage 1 cap of 128 made every CoT/direct ratio a lower bound. The CoT cap is raised to 512 at L4 and L8 in Tier X, and to 256 in Tier P. Fits and ratios involving a censored arm are labelled as bounds.
6. **Bounds logic.** A model that succeeds proves that the minimum size needed is at most its size. A model that fails proves nothing about minimum size without a complexity assumption, which is stated wherever it is used.
7. **Evaluation.**
   - Fresh samples every time.
   - Samples are paired across conditions that share a model, i.e. stitching and loop scaling.
   - n = 512 for k\* during training and n ≥ 2048 for decisive comparisons, with accuracy reported on a finer k grid around the 90% edge.
8. **Uncertainty.** Bootstrap over seeds × instances for all headline quantities.
9. **Pre-registration.** Decision rules are frozen before each phase.

**Metrics:**

- **k\*:** the largest k with accuracy ≥ 0.9 at every evaluated k' ≤ k;
- accuracy curves around the edge;
- steps to plateau;
- FLOPs per correct answer;
- per-step reliability p;
- OOD retention (accuracy at N_i divided by accuracy at N1);
- Δk\* from test-time loop or layer repetition.

---

## 7. Experiments

### 7.1 B1: Can weights replace the loop, and what sets the limit? (B-C1, B-C2)

**Arms.** D (direct, curriculum), D-int, F, CoT, CoT-echo, and on T4 only W-TTC:

- **D-int:** stepwise internalisation (Deng et al. 2024), starting from a CoT model at the cap. The written steps are removed on a curriculum.
- **F:** filler tokens, matched in count to CoT.
- **W-TTC:** per-instance test-time training on in-context demonstrations, FLOP-matched to CoT.

**Sweeps.**
- **Stage 1 (done):** A5 and Z60; D and F at L ∈ {2, 4, 6, 8}; CoT and CoT-echo at L ∈ {4, 6, 8}; d = 128; RoPE and NoPE; 3 seeds.
- **Depth × width:** L ∈ {2, 4, 6, 8, 10, 12, 16, 20, 24} × d ∈ {64, 128, 256}, D arm.
- **Heads at fixed attention parameters:** h × head_dim ∈ {2×64, 4×64, 8×64, 8×16} at L8 d128.
- **Aspect ratio at about 3M parameters:** (L, d) ∈ {(4, 256), (16, 128), (32, 64), (64, 64)}, with depth-scaled initialisation and training stability recorded as an outcome.
- **Group ladder:** S4 and PSL(2,7), D arm at L ∈ {2, 4, 8, 16} × d ∈ {64, 128}; CoT at L4; D-int at L8. Each with 3 seeds.
- **Tier M:** both shapes, D arm, A5; CoT and D-int on L32 d384.
- **Uncensored CoT:** cap 512 at L4 and L8.

**Predictions.**
- **H_C:** direct k\* on A5 and PSL(2,7) is bounded and grows with depth; direct succeeds on Z60 at the same depths; F ≈ D; CoT k\* exceeds direct k\* at every depth.
- **The group ladder:** on S4, direct k\* is unbounded above some constant depth, as on Z60 though possibly needing more layers.
- **B-C2:**
  - width has no effect at fixed depth on A5, from 0.2M to 60M parameters;
  - the PSL(2,7) depth law has the slope of A5's;
  - at fixed parameters, k\* rises with depth until training becomes unstable.

**Decision rules.**
- **B-C1.** H_A survives if the better of D and D-int reaches k\* ≥ 0.8 × k\*(CoT) on A5 at every depth and width. H_A is falsified on serial tasks if all three hold:
  - (1) direct k\* on A5 is bounded and scales with depth, not width;
  - (2) direct k\* is high on Z60 at the same depth;
  - (3) CoT k\* exceeds direct k\* outside the CIs.

  The result is inconclusive if direct also fails on Z60, which would point to learnability, not expressivity.
- **B-C2** holds if all three hold:
  - (i) the slope of log₂ k\* on L has a 90% CI excluding 0 on A5 and on PSL(2,7);
  - (ii) the width coefficient's CI includes 0 and the width effect is smaller than one k-grid step at every tested depth, Tier M included;
  - (iii) the deepest trainable shape in the aspect-ratio sweep reaches ≥ 4× the k\* of L4 d256 at equal parameters.

  It fails if width moves k\* beyond seed variation at ≥ 2 depths. It is **qualified** if width matters on PSL(2,7) but not on A5: then "width is irrelevant once the state fits".
- **The group ladder supports the complexity framing** if S4's direct k\* reaches the cap at some L ≤ 8 while A5's does not. It **weakens** the framing if S4 is bounded like A5 at every depth.

From the depth sweep, X(k), the smallest L reaching each k, is reported per group with the bounds logic of §6.6.

### 7.2 B2: Are layers, loops and repeated layers the same computation? (B-C3)

**Loop arms** (A5, direct):
- **Base design:** n_unique ∈ {1, 2} shared blocks applied cyclically to effective depth L ∈ {8, 16, 32}, with the input embedding re-added at each loop.
- **Comparisons:** untied models of the same L, and untied models with the same number of unique layers (L = n_unique).
- **Test-time loop scaling:** every trained looped model is re-evaluated at 0.5–4× its trained loop count.
- **Random loop count:** one arm trains with a random loop count.
- **Truncated-gradient arm:** gradients flow through only the last m iterations, with m = 1 and m = n/2.
- **Extension:** loop count proportional to log k, or a learned halting criterion. This tests whether latent computation that grows with k matches CoT at every k.

**Post-training layer repetition (stitching):**
- **S0, zero-shot screen.** In a trained untied model, the block of layers x..y is applied r times: schedule 0..y, then (x..y) × (r − 1), then y+1..L−1. All windows of width 1, 2 and 4 are tested with r ∈ {2, 3}, on paired samples. Run on L8, L10, L12 and L16, RoPE and NoPE, 3 seeds, on loop-trained models for comparison, and on every Tier P model after its D fine-tune.
- **S1, stitch and heal.** The best and a median S0 window are duplicated and fine-tuned for N steps. Two controls: the original model fine-tuned for the same N steps, and a model trained from scratch at the stitched depth.
- **Probe.** A linear probe per layer decodes the running product at each position, to locate layers that act as a composition step.

**Readings**, defined against the plateau protocol:

| Outcome | Reading |
|---|---|
| k\*(looped, L) ≈ k\*(untied, L), reached in fewer steps | Same computation. Looping adds efficiency, not capability |
| k\*(looped, L) > k\*(untied, L = n_unique) | The loops supply serial computation. Faster learning cannot raise a ceiling set by depth |
| Truncated-gradient k\* ≈ full-gradient k\* | The extra gradient contributions were not the cause |
| More loops at test time raise k\* | Computation added without training. The shared block is a repeatable operator |
| k\*(looped, L) > k\*(untied, L) | An inductive bias beyond depth: weight sharing changes what is learned |
| Test-time Δk\*: looped ≫ best untied S0 layer | Weight sharing teaches repeatability; untied layers acquire it only by accident |
| S1 ≈ from scratch at the stitched depth, and > the fine-tune control | Depth can be added after training |

**Decision rule.** B-C3 holds if both conditions hold at L = 8 and 16:

- k\*(looped, L) lies within seed variation of k\*(untied, L);
- the truncated-gradient arm lies within seed variation of the full-gradient arm.

It fails if looped k\* falls below untied k\* outside seed variation, which would mean that distinct parameters matter beyond depth. Stitching is reported descriptively, by layer position, depth, positional encoding and tier.

**Admission rule exported to Strand A.** A block of layers of a pretrained model may be repeated in the joint proposal's depth arm A2a(b) only if S0 on that model shows that repeating it lowers held-out accuracy by no more than 2 points.

### 7.3 B3: Does pretraining change anything? (B-C4)

**Cells** (A5 unless stated; full fine-tuning under the protocol of §6):

| Cell | Model(s) | Initialisation | Arm |
|---|---|---|---|
| P-D | all four panel models | pretrained | D |
| P-CoT | Qwen3-0.6B | pretrained | CoT (parent for D-int) |
| P-Dint | Qwen3-0.6B | from P-CoT | D-int |
| P-Z60 | Qwen3-0.6B | pretrained | D on Z60 (learnability at scale) |
| P-rand-D | Qwen3-0.6B, Llama-3.2-1B configurations | random | D |
| P-stitch | every P-D model | from P-D | S0; S1 on the best window of Qwen3-0.6B |
| P-loop | Qwen3-0.6B | from P-D | Middle block retrofitted as a loop, fine-tuned, evaluated at 1–4× loops |

**Predictions.**
- **Depth orders the panel.** k\*(P-D) is ordered by depth, not by parameters: SmolLM2-360M ≥ the Qwen3 pair > Llama-3.2-1B.
- **Width doesn't matter.** k\*(Qwen3-0.6B) ≈ k\*(Qwen3-1.7B).
- **Pretraining doesn't matter.** k\*(P-D) ≈ k\*(P-rand-D) for the same configuration.
- **Internalisation doesn't help.** k\*(P-Dint) ≤ k\*(P-D).
- **CoT reaches the cap.**

**Decision rules.**
- **H_A at scale.** H_A survives at scale if the better of P-D and P-Dint on Qwen3-0.6B reaches ≥ 0.8 × k\*(P-CoT). The headline then changes from "necessity" to "scale-dependence", and the Tier X verdict is reported as a small-model result.
- **Pretraining effect.** It is k\*(P-D) / k\*(P-rand-D). Pretraining is declared to matter if this ratio is ≥ 2 in either configuration.
- **B-C2 at scale** fails if either of the following holds:
  - the Qwen3 width pair differs by more than one k-grid step;
  - Llama-3.2-1B exceeds both 28-layer models.

### 7.4 B4: What does CoT do where it helps? (B-C5)

**Design.** On frozen Tier X CoT models and on P-CoT:

- state corruption at step j;
- foreign-instance and shuffled traces;
- a linear probe for the final answer before any CoT;
- substitution of the best class-level steering vector;
- accuracy against per-step reliability (pᵏ).

Results are reported separately for k ≤ k\*(direct) and k > k\*(direct).

**Decision rule.** H_A survives if corruption-following ≤ 20% and foreign traces retain ≥ 50% of the CoT gain. It is falsified if corruption-following ≥ 80% and foreign traces retain ≤ 10%. Intermediate results are reported as mixed, by k.

### 7.5 B5: What extrapolates? (B-C6)

Three designs. Each makes a different statement.

**(a) Strategy novelty (T3, T4).**
- **Design:** trained at N1 and tested at N1–N4, with arms D, D-int, CoT, and test-time loop scaling of B2's looped models.
- **Positive control:** the held-out strategy appears in a small fraction of training traces.

**(b) Length per group (N2, group ladder).**
- **Design:** for every Tier X model in B1 and B2, accuracy at 1.5× and 2× the longest training length.
- **Prediction (from Liu et al.):** direct models on S4 and Z60 learn shortcuts that fit in distribution and fail at N2, while CoT and looped models with test-time loops retain accuracy.
- **What it contributes:** whether a model generalises in length depends on whether it learned a shortcut or an iterable step, and the complexity class determines which is available.
- The stitching result, a training-free gain on A5 at 1.2× the training length, is the first data point.

**(c) Complexity transfer (T6, N4c).**
- **Design:** trained on solvable subgroups of S7 only, tested on A5 and PSL(2,7), arms D, CoT and looped.
- **Prediction:** CoT and looped models transfer, because the per-step operation is the same permutation composition. Direct models do not, because whatever shortcut they learned is specific to the training groups.
- **Positive control:** 1% of training words drawn from A5.

**Decision rules.**
- **(a)** H_A is falsified on B-C6 if CoT retention minus direct retention at N4 is > 0, with the 95% CI excluding 0, under both positional encodings.
- **(b)** Reported descriptively, per group and arm.
- **(c)** Supports "the step transfers, the chain does not need to be seen" if CoT retention on the test groups is ≥ 0.8 × its in-distribution accuracy at k ≤ 16, and direct retention is ≤ 0.5. If both arms are at chance at N4 or N4c, the split is re-run at Tier M before the verdict is final.

**Why extrapolation is tested from scratch, not on pretrained models.** Pretraining coverage cannot be audited, so a pretrained model's "novel" strategy may not be novel. Tier P therefore enters B5 only in an open-weight check: freshly generated T4 instances, thinking vs. no-thinking, at N2, N3 and operational N4. It is reported as suggestive. The strong statement about extrapolation comes from (c): training on one complexity class and testing on another, with the training data fully known.

---

## 8. Results to date (Tier X)

All results are from scratch, at 0.2–6.3M parameters. Details are in `b1_stage1_results.md`.

**Stage 1** (168 cells, 3 seeds, d = 128):
- **Direct and filler are bounded on A5.** k\* ≤ 24 in all 48 A5 cells, all stopped on plateau.
- **Direct grows with depth.** Median direct k\* is 4, 6–8, 16 and 24 at L = 2, 4, 6 and 8.
- **The Z60 control rules out under-training.** Z60 direct medians are 64–128 at the same depths.
- **Filler never helps** (F ≤ D).
- **CoT reaches the cap.** It reaches 128 in all 18 A5 cells, from L4 up. All 13 CoT cells below the cap had per-step reliability ≥ 0.999.
- **The B-C1 falsification conditions (1)–(3) hold.**

**D-int** (18 cells): k\* = 3–8, all on plateau, below plain D. The better of D and D-int is ≤ 24, against 0.8 × 128 ≈ 102. **H_A is rejected on A5 at every depth tested, at small scale.** The margin is a lower bound, because CoT is censored at 128.

**Width and depth** (seed 0; replicates pending):

| A5 direct k\* | d64 | d128 | d256 |
|---|---|---|---|
| L4 | 6 | 6–8 | 6–8 |
| L8 | 16–32 | 8–24 | 32 |
| L10 / L12 / L16 | | 32–48 / 32 / 64 | |

- **Width has no measurable effect.** L8 d64 (0.4M) matches L8 d256 (6.3M), and beats L4 d256 (3.2M) by 3–4× with an eighth of the parameters.
- **The depth slope flattens.** Beyond L8, depth adds about 0.25 log₂ k\* per layer, against about 0.43 for L2–L8.
- **Bounds.** k ≤ 64 is solvable by L16 d128 (3.2M). No bound exists yet for k = 128.

**Heads** (L8 d128; 15 of 18 cells; provisional):
- **Under RoPE, more heads help.** Every multi-head variant reaches 32–48, against a baseline median of 24. That includes 8×16, which has the same attention parameter count as the baseline.
- **Attention parameters don't.** Quadrupling them adds nothing beyond that.
- **Under NoPE there is no effect.**

**Stitching, S0** (seed 0):

| Model | Baseline k\* | Best stitched k\* | Typical stitched k\* |
|---|---|---|---|
| L8 RoPE | 24 | 24 (last layer) | 0–4 |
| L8 NoPE | 24 | 8 | 0–1 |
| L16 NoPE | 64 | 48 | 0–12 |
| L16 RoPE | 64 | 96 (layer 12 ×2/×3; layers 10–13 ×2) | early 0–16; late ≈ baseline |

- **Repetition is destructive almost everywhere.**
- **One exception.** In L16 RoPE, repeating layer 12 moves the 90% edge from k ≈ 90 to about 100, and raises accuracy at k = 112 from 0.13 to 0.56–0.63 (paired, n = 2048). The longest training length was 93, and no training was involved.
- **The gain saturates.** It peaks at the second application.

**Pending:** B-loop (15 cells), L10–L16 seed replicates, the remaining head cells. **Not yet run:**
- the aspect-ratio sweep;
- the group ladder;
- the truncated-gradient arm;
- S0 replicates and S1;
- Tiers M and P;
- uncensored CoT;
- B4 and B5.

---

## 9. Interpretation

| B-C1 | B-C2 | B-C3 | B-C4 | Reading |
|---|---|---|---|---|
| C | H | H | H | **Serial computation is a resource that depth, loops or tokens supply, and they are interchangeable.** Weights are needed for the step, not the chain. A model specialised for reasoning should be narrow, with serial compute supplied on demand |
| C | H | F (looped < untied) | H | Depth matters, and so do distinct parameters per layer. "Deep and narrow" holds; "loop a small block" does not |
| C | H | – | F (pretrained ≫ random) | Pretraining supplies something depth does not. The shape law from small models does not carry over to practice |
| A at scale | – | – | F (D-int works at scale) | Internalisation depends on scale. Reasoning tokens are a small-model necessity and a large-model convenience |
| C | F (width matters) | – | – | The depth law is an artefact of small models |
| C | qualified (width matters on PSL(2,7) only) | – | – | Width is irrelevant once the state fits. Narrowness has a floor set by state size |

**Group ladder.** If S4 is unbounded and A5 is bounded, the learned limit tracks the solvable/non-solvable boundary that theory draws. The paper can then state its result per complexity class rather than per task. If S4 is bounded too, the limit is a learnability property of non-commutative composition, and the claim narrows to "these tasks".

**Extrapolation.** If the step transfers across class in T6 while direct does not, reasoning tokens extend reach to problem classes never seen in training, provided the step is shared. That is a stronger and more precise statement than "CoT generalises". If CoT fails at N4 on T3 and T4 as well, tokens extend reach to longer and recombined problems, not to new strategies.

**Architecture.** The first row points towards the narrowest model that still represents the step, with serial compute supplied adaptively by loops or tokens. A fixed deep stack is the special case where that compute is decided in advance, and it inherits a ceiling. Three caveats:

- knowledge needs width (Saunshi et al.);
- serial latency grows with depth;
- the PSL(2,7) result sets the floor on width.

The cost frontier from B1–B2 gives the problem size above which thinking is cheaper than depth.

---

## 10. Threats to validity

| Threat | Mitigation |
|---|---|
| Learnability mistaken for expressivity | Z60 control at every tier; S4 as an intermediate rung; curriculum; plateau-confirmed stops |
| Weak direct baseline | Separate hyperparameter search, an internalisation arm, identical protocol |
| Small-model results don't transfer | Tier M at 57–59M; the Tier P panel with random-initialisation controls; claims framed by complexity class; verdicts qualified "at small scale" until Tier P has run |
| Pretrained architecture idiosyncrasies | Admission conditions; configurations recorded; excluded families listed |
| Tier P seeds | A second seed on decisive cells; effects below one k-grid step not interpreted |
| P-rand budget-limited | Stop reason recorded; k\* labelled a lower bound if the plateau is not confirmed |
| Tokenisation differs across panel models | Single-token mapping for every element; same separator; format identical to Tier X |
| Stitching gains are threshold noise | Paired samples, n ≥ 2048, a finer k grid, ≥ 3 seeds |
| Deep-narrow instability mistaken for a capacity limit | Depth-scaled initialisation; instability recorded; failed shapes not counted against B-C2 |
| T6 permutation encoding adds a parsing burden | Single-step accuracy ≥ 99% on every test group before transfer is scored; the positive control |
| Censored curves | Rule 6.5; raised caps |
| Positional-encoding artefacts | RoPE and NoPE as factors in Tiers X and M |
| N4 floor effect at small scale | Positive controls; Tier M re-run |
| Cloud nondeterminism | Seeds and library versions logged; one Tier X cell re-run on both platforms to check agreement within seed variation |
| Forking paths | Decision rules frozen before each phase |

---

## 11. Compute

### 11.1 Hardware

The local machine is an M4 Pro with 48 GB, running torch/MPS at about 5 TFLOP/s effective on Tier X models. Remote compute is RunPod, with a budget of about $200.

**Choice: one large GPU for Tiers P and M, one cheap GPU for Tier X, no multi-GPU training.**
- **Every cell fits on one GPU.** The largest, Qwen3-1.7B under full AdamW fine-tuning, needs about 28 GB plus activations.
- **Parallelism comes from running independent cells, not from splitting one cell.** Distributed training would cost engineering time and communication overhead for no benefit at ≤ 1.7B parameters.
- **Tier X models are too small to fill a large GPU.** They are packed four to eight per card as separate processes.

| Workload | GPU (RunPod, Nov 2026) | Price/h | Why |
|---|---|---|---|
| Tier P, Tier M | 1× RTX PRO 6000 96 GB (Blackwell) | $2.69 | Measured (research_notes/remote_bench_pro6000.md): 30–100k tok/s on the panel at 43–70% MFU (against an estimated peak), and 0.4–0.5M tok/s for Tier M. Qwen3-1.7B peaks at 63 of 96 GB with full AdamW. Chosen over the H100 SXM ($4.39/h), whose benchmark pod never finished setup; small models rarely reach this MFU on an H100, so its paper cost advantage (≤ 20%) is unlikely to hold |
| Tier X sweeps | 1× RTX 4090 24 GB, or the same PRO 6000 | $0.89 / $2.69 | Tier X runs fp32 without TF32, where the 4090 gives about twice the throughput per dollar. Running Tier X on the PRO 6000 after the P/M queue costs roughly twice as much but needs no second pod |

### 11.2 Budget

Tier P/M cells are capped by training tokens (`max_tokens`), not wall-clock, so k\* lower bounds do not depend on which card ran them. Wall-clock caps remain only as cost guards.

Tier P/M costs use the measured throughput, plus 17% evaluation overhead (measured on the convergence probe). Tier X costs are scaled from measured local cell times: about 120 M4-Pro-hours for the small queue, assumed 5–10× faster on a 4090 running four packed workers. Each Tier P cell is capped at 0.3B tokens. The probe reached k\* = 8 on Qwen3-0.6B in 72M tokens and was still climbing, so the cap is about 4× the probe's budget.

| Item | Cells | Estimate |
|---|---|---|
| Benchmark and harness shake-down (spent, including two aborted H100 pods) | – | ~$5 |
| Tier P lr pilot (4 models × 3 lr, 15 min each) | 12 | ~$9 |
| Tier P: D on four models, ≤ 0.3B tokens (measured $2.2–7.4 per cell before eval) | 4 | ~$21 |
| Tier P: CoT, D-int, Z60 on Qwen3-0.6B, ≤ 0.3B tokens each | 3 | ~$14 |
| Tier P: P-rand-D (Qwen3-0.6B configuration, ≤ 0.6B tokens) | 1 | ~$8 |
| Tier P stitching (on the pod) | 4 | ~$3 |
| Tier M (two shapes × D, CoT on L32 d384, D-int; 2 seeds; ≤ 1B tokens each) | 8 | ~$19 |
| Tier P: second seeds on decisive cells | 2 | ~$10 |
| Tier X (4090; about twice this on the PRO 6000) | 104 | ~$20 |
| Pod volumes while stopped, network volume and egress | – | ~$10 |
| Reserve (reruns, token overrun, Llama-3.2-1B random init, raising the token cap) | – | ~$81 |
| **Total** | | **~$200** |

Stitching screens and evaluation-only work (B4, S0 on small models) run locally. If Tier P cells run to the token cap rather than plateauing, the reserve covers doubling the cap on the whole panel (about +$21) with room to spare. Beyond that, the order of cuts is:

1. Tier M second seeds;
2. then Qwen3-1.7B. Dropping it loses the width contrast at fixed depth (Qwen3-0.6B vs 1.7B, both 28 layers), so it goes last.

### 11.3 Engineering (implemented 26 Nov 2026)

- **Precision policy.** Tier X is strict fp32 everywhere, with TF32 off on CUDA, so cloud Tier X cells are arithmetically comparable with the local MPS cells. Tiers M and P opt into bf16 autocast with fp32 master weights (`amp: bf16`). Cells run under bf16 carry a `_bf16` name suffix. `b1_precision.yaml` runs the same A5 L8 d128 cell in fp32 and bf16 (3 seeds) on the small pod first; it bounds how far bf16 could move a Tier M/P k\*. If the k\* gap exceeds one eval-grid step, Tier M reruns in fp32.
- **Runtime** (`train/runtime.py`).
  - `torch.compile` and fused AdamW on CUDA; compilation does not change precision.
  - A vectorised batch sampler on CUDA, tested equal to `encode()`. It uses a different random stream, so each cell uses one sampler throughout.
  - Micro-batching (gradient accumulation) for the large models.
  - A training-token cap (`max_tokens`, stop reason "tokens") as the hardware-independent budget, plus a wall-clock cost guard (`max_time_s`). k\* is a lower bound under either.
- **Checkpoint/resume.** An atomic checkpoint (model, optimiser, curriculum state, all RNG states) every `ckpt_every_s` seconds. A resumed cell is bit-identical to an uninterrupted one (unit test). The checkpoint is deleted once `model.pt` and `final.json` exist.
- **Tier P loader** (`models/pretrained.py`).
  - Admits dense full-attention decoders only (qwen3, llama, olmo2, gpt_neox).
  - Task tokens are mapped onto existing word tokens, and logits are taken from the matching output-embedding rows.
  - KV-cached greedy decoding for CoT evaluation, tested equal to uncached decoding.
  - `set_layer_schedule` for stitching and loop retrofit, and `init: random` for P-rand.
  - The lr is chosen per model from a 15-minute pilot (`lr_from`).
- **Queue runner** (`scripts/remote/`).
  - YAML grids are listed in a queue file and run in order by N workers. Each cell is claimed by an exclusive lock, so no cell runs twice.
  - Crashed cells are logged to `failed.json` and skipped. D-int cells whose parent is unfinished are deferred to a later pass.
  - Weights are prefetched in the background; data is sampled online, so there is nothing to stage. Stale locks from a preempted pod are cleared at start.
  - `AUTO_STOP=1` stops the pod when the queue is empty.
- **Pods.** Everything persistent (repo, venv, HF cache, compile cache, runs) lives on the network volume at `/workspace`.

  | Pod | Hardware | Volume | Queue | Workers | Content |
  |---|---|---|---|---|---|
  | Large | RTX PRO 6000 96 GB (benchmarked), ≥ 64 GB RAM, ≥ 8 vCPU | 100 GB | `queue_large.txt` | 1 | lr pilot → P main (four models, ≤ 0.3B tokens each) → CoT and Z60 on Qwen3-0.6B → P D-int → P stitch → P-rand (Qwen3-0.6B) → Tier M → M D-int |
  | Small | RTX 4090, ≥ 32 GB RAM, ≥ 8 vCPU | 30 GB | `queue_small.txt` | 4 | Precision check → S4/PSL27 ladder → L20/L24 → aspect extremes → ladder D-int → uncensored CoT |

- **Entry points.**
  - `setup.sh`, `large.sh`, `small.sh`.
  - `smoke_small.sh` (~5 min) and `smoke_large.sh` (~15 min): new groups, bf16 path, TF32 policy, kill-and-resume, parallel locks, Tier P direct/CoT/D-int, KV-cache equality, stitching, random init, Tier M build.
  - `bench_large.sh` (30 min: throughput, MFU, memory, $/cell for the panel and the Tier M shapes, then a convergence probe; price and peak FLOP/s are looked up from the GPU name).
  - `push.sh` and `pull.sh`. Results are always pulled; weights only with `--with-models`. Tier P weights (0.7–3.4 GB each in bf16) stay on the volume, which is why P stitching runs on the pod.
- **Not yet implemented.** The truncated-gradient loop arm, depth-scaled initialisation, the P-loop retrofit training arm, and T6 permutation encoding. None is in the first queues.

---

## 12. Schedule

Weeks count from 30 November 2026.

| Weeks | Local (M4 Pro) | Remote (RunPod) |
|---|---|---|
| 0 | B-loop, L10–L16 replicates, remaining heads; CUDA, checkpointing and Tier P loader | Benchmark pod |
| 1 | S0 replicates, probe, B4 on existing checkpoints | Tier X batch on 4090s (group ladder, aspect ratio, truncated gradients, L20/L24, uncensored CoT); Tier P D cells |
| 2 | Analysis; depth law and cost frontier | Tier P CoT, D-int, Z60, P-rand; Tier M |
| 3 | P-stitch S0 on downloaded checkpoints | S1, P-loop, second seeds; T6 |
| 4 | B5 analysis; skeleton → draft | Reserve |

At this pace the B3 verdict and the depth law arrive about three weeks earlier than the local-only plan. The external draft waits for both.

---

## 13. Scope

**In scope:**
- class-level substitutability of reasoning tokens on tasks of known complexity;
- the architectural quantities that bound single-pass computation: depth, width, heads, weight sharing, layer order, pretraining;
- extrapolation in length, in strategy and across complexity class.

**Excluded:**
- **whether RL creates or only selects capability** (Yue et al.; Venhoff et al.; Yuan et al.; Zhang et al.), which needs RL at a scale this design cannot reach. B1 and B3 test the activation view these studies support at the level of weights, not through RL;
- **P-complete tasks** (circuit value) and continuous-thought models, which are extensions;
- **knowledge capacity** of narrow or looped models, which is cited (Saunshi et al.), not measured;
- **CoT faithfulness as explanation**;
- **efficiency engineering** beyond FLOP accounting.

---

## 14. Deliverables

1. Verdicts on B-C1 to B-C6 per task class.
2. A depth law X(k) per group, with width invariance tested from 0.2M to 1.7B parameters.
3. A cost frontier between depth, loops and tokens.
4. Stitching and loop results at three scales, and the admission rule for A2a(b).
5. A pretrained vs. random-initialisation comparison on a depth-contrasting panel.
6. A complexity-transfer result (T6).
7. An open task-generator library covering the group ladder and the permutation encoding.

---

## 15. Amendment (28 Nov 2026): experiments added after review

*Added after the results to date were seen and two external reviews were received, so these are **not** pre-registered in the sense of §3. Their decision rules were fixed before any of them ran. They are given in full in `strand_b_results/experiments_plan.md`; the text of §1–14 is unchanged.*

| ID | Experiment | Config | Claim | Why it was added |
|---|---|---|---|---|
| E1 | Heads vs. attention width at d128 (7 shapes × L8 RoPE/NoPE + L4 RoPE × 3 seeds) | `remote/b1_shapes.yaml` | B-C2 (heads, width) | Heads and attention width are collinear in `b1_heads` |
| E2 | Operator size: L8 d64 with 1 × 64 heads or a 16× MLP for PSL(2,7)/A5/S4; S5 ladder | `remote/b1_opsize.yaml` | B-C2 group ladder | The d64 cells confound residual width, head width and MLP size. Zhang et al. 2026 (2607.20594) attribute the cost to group order |
| E3 | A5 L24/32/48 at lr 3e-4, 4× patience, cap 512 | `remote/b1_depth_form.yaml` | B-C2(i) lawful form | The L24 break: optimisation or capacity? |
| E4 | Pythia-410M checkpoints step0–step143000 × 3 lrs; Qwen3-0.6B at lr 3e-5 / 1e-5 | `remote/p_pythia.yaml`, `remote/p_lowlr.yaml` | B-C4 | Pretraining amount, architecture and the lr choice are confounded in the one-model result |
| E5 | 4× patience on the cells that decide claims (24 instead of 75) | `remote/b1_patience4_trim.yaml` | §6 plateau rule | The full `b1_patience4` is mostly d64 PSL(2,7) at k\* ≤ 2 |
| E6 | D-int with linear removal (A5); D-int on Z60 | `b1_dint_controls.yaml` (local) | B-C1 D-int arm | Schedule differs from Deng et al.; no positive control |
| E7 | Eval-only: accuracy at every k (n = 512–2048), per-step accuracy by chain position | `eval/probe.py` | B-C5 | Holes in S4 plain-CoT RoPE runs (first results in the plan) |

**Code added for these.** All of it is covered by tests:
- `d_ff_mult` (MLP width);
- `revision` (Hugging Face checkpoints; GPT-NeoX admitted);
- `removal_step` (linear D-int schedule);
- the group S5;
- `eval/probe.py`.

**Scope changes.**
- B-C3 is restated "at equal depth": the parameter-matched comparison is covered by 2607.20594.
- T6 (B-C6c) and loop reconciliation are optional and are not needed for the Strand B write-up.

## References

*Entries marked † are recent and must be verified before publication.*

Balesni et al. Latent two-hop reasoning. · Barrington 1989. Bounded-width polynomial-size branching programs recognize exactly those languages in NC¹. · Barrington & Thérien 1988. Finite monoids and the fine structure of NC¹. · Deng et al. 2024. Implicit chain of thought via stepwise internalisation. · Feng et al. 2023. Towards revealing the mystery behind chain of thought. · Geiping et al. 2025†. Scaling test-time compute with latent reasoning: a recurrent-depth approach. · Kaplan et al. 2020. Scaling laws for neural language models. · Kim et al. 2023†. SOLAR 10.7B: depth up-scaling. · Lanham et al. 2023. Measuring faithfulness in chain-of-thought reasoning. · Li, Liu, Zhou & Ma 2024. Chain of thought empowers transformers to solve inherently serial problems. · Liu et al. 2023. Transformers learn shortcuts to automata. · Liu et al. 2024†. MobileLLM. · McLeish et al. 2025†. Retrofitted recurrence in pretrained language models. · Merrill & Sabharwal. The expressive power of transformers with chain of thought. · Merrill, Petty & Sabharwal. The illusion of state in state-space models. · Pfau, Merrill & Bowman 2024. Let's think dot by dot. · Saunshi et al. 2025†. Reasoning with latent thoughts: on the power of looped transformers. · Sun et al. 2024†. Transformer layers as painters. · Venhoff et al.† Base models know how to reason. · Yang et al. 2023†. Looped transformers are better at learning learning algorithms. · Yuan et al.† From f(x) and g(x) to f(g(x)). · Yue et al. Does reinforcement learning really incentivize reasoning capacity? · Zhang et al.† Interplay of pre-, mid- and RL training. · Model cards: Qwen3-0.6B-Base, Qwen3-1.7B-Base, SmolLM2-360M, Llama-3.2-1B, Qwen3.5-0.8B, Gemma 3 1B (Hugging Face, configurations read 26 Nov 2026). · RunPod pricing, November 2026 (via altstreet.investments and computeprices.com).
