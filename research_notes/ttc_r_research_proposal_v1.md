# What Does Test-Time Reasoning Actually Buy? A Decomposed, Falsifiable Test of the "Activation-Steering" Hypothesis

*Research proposal, v2. Builds on `experiment_design_v0.md`. v2 changes: compute envelope (§4.0), C3 bar set to N4, T5 and arm L moved to stretch, two-family open-weight replication (Qwen + Gemma).*

---

## Abstract

Reasoning models spend thousands of tokens before they answer. One view, the **activation hypothesis (H_A)**, says this is an expensive way to push the network into an activation state that the right weights could reach in a single forward pass. On this view the model only interpolates over memorised primitives, and RL training only selects behaviours that already exist. The competing **computation hypothesis (H_C)** says the tokens act as an unrolled recurrence. They add serial depth and working memory that no fixed-depth pass has, whatever its weights.

Taken as one claim, H_A can't be tested. Weights that output the right answer for a given problem always exist: fine-tune on the answer and you have them. This proposal splits the question into four claims (C1–C4) that don't overlap and together cover it. Each claim has its own experiment, its own manipulated variable and a decision rule fixed before any data comes in. The decisive tests use small transformers trained from scratch on synthetic tasks whose training coverage and computational complexity we know exactly. All full training fits on a single machine (≤ ~400M parameters as the default, 1–3B as the ceiling). A replication tier then carries the key comparisons over to two open-weight model families with different capability focus (Qwen and Gemma, up to 26B dense / 40B MoE for inference and parameter-efficient methods), using contamination-free tasks generated at runtime.

---

## 1. The hypothesis under test

**H_A (activation view).** For any task, a reasoning model's chain-of-thought (CoT) benefit can be matched by a suitable change to weights or activations (ΔW, a steering vector, a soft prompt) with an immediate answer. Reasoning tokens don't add computation. They act as a search through activation space until existing interpolative circuits fire. RL reasoning training only reweights capabilities that the base model already has.

**H_C (computation view).** T reasoning tokens give roughly T × depth sequential operations plus an external scratchpad. For tasks whose minimum serial depth exceeds what one pass provides, no ΔW of bounded depth matches CoT. Fixed-depth, log-precision transformers sit in TC⁰. Composing elements of a non-solvable group such as A5 is NC¹-complete. CoT with poly(n) steps reaches P (Merrill & Sabharwal; Feng et al. 2023; Li, Liu, Zhou & Ma 2024).

H_A and H_C are not exhaustive opposites. They can each hold for different task classes, for different parts of the pipeline (inference vs. training), or for different distances from the training distribution. That is why the question has to be decomposed.

## 2. Two conceptual fixes before the claims

1. **"There exist weights that solve this" is always true, so it can't be tested.** The testable versions are:
   - **(a) Class-level ΔW:** one weight or activation change, fixed before test time, that matches CoT on *held-out* instances of a task class.
   - **(b) Instance-level ΔW:** a change computed per problem from the problem alone. This *is* test-time compute, carried out in weight space (e.g. test-time training on ARC). It has to be compared with token-space CoT at matched FLOPs, not with zero compute.

   A hypernetwork that emits ΔW is just a bigger fixed-depth network and has the same ceiling.

2. **"No extrapolation" doesn't imply "no need for tokens."** Every step of an A5 product is pure table lookup (interpolation), yet the composition of k steps needs depth that grows with k. CoT is a for-loop. A class-level ΔW tries to unroll the loop into the weights, and unrolling only covers the iterations you unrolled.

## 3. Claim structure (MECE)

A correct answer from a reasoning model depends on three things: **(i)** what training put into the weights, **(ii)** what the inference procedure does with those weights, and **(iii)** where the test problem sits relative to the training distribution. The four claims split this space by *which factor is manipulated while the others are held fixed*:

| # | Claim (H_A's position) | Question | Manipulated | Held fixed | Experiment |
|---|---|---|---|---|---|
| **C1** | *Substitutability:* a class-level ΔW with direct answers can match CoT | Do tokens add computation that **no** fixed-depth weights can supply? | Inference arm (direct / internalised / filler / CoT / latent loop), each with its weights optimised separately; model depth and width | Training distribution = test distribution (in-distribution) | **E1** |
| **C2** | *Mechanism:* in a model where CoT helps, the help comes from steering, not from computing on the written state | Given **fixed** weights, is the CoT causally used as working memory? | Interventions on the CoT and the activations (corruption, filler, shuffled/foreign CoT, steering-vector substitution, probes) | Weights, test distribution (in-distribution) | **E2** |
| **C3** | *No extrapolation:* CoT gives no advantage over direct answers beyond the training distribution | Does CoT extend *reach* to **N4** (never-demonstrated strategies) more than direct answering does? N2/N3 are reported as secondary | Distance of test problems from training (novelty levels N1–N4) | Training procedure, inference arms | **E3** |
| **C4** | *Selection only:* RL reasoning training reweights existing capabilities and creates none | Does RL expand the set of problems the model can solve at all? | Training procedure (base / SFT / RL; edge-of-competence of RL data) | Inference arm (CoT); evaluation set | **E4** |

**Why the claims don't overlap.** C1 asks an existence question over weight space, with weights re-optimised per arm. C2 asks a mechanism question about *one* set of weights. C1 and C2 are both strictly in-distribution. C3 is the only claim that varies distance from training. C4 is the only one that varies the training procedure. An outcome on one claim doesn't logically settle another. For example, tokens can be computationally necessary (C1 falsified) while RL only selects (C4 holds). That exact pattern is a live possibility.

**Why they cover the question.** Every way a reasoning model could beat a direct-answering one comes from inference (C1 in principle, C2 in practice), from training (C4), or from where the test problem sits (C3). Training × distance is covered by evaluating E4 at N1–N4. Inference × distance is C3.

**Shared premise, not a claim.** Both views agree that the primitives (single-step facts or rules) are in the weights. We check this as a control in every experiment (single-step accuracy ≥ 99%) rather than test it as a hypothesis. When this premise fails, results for that cell are discarded.

**Out of scope.** Whether CoT text is a *faithful explanation* to humans (only its causal role matters here), alignment or monitorability, and efficiency engineering beyond FLOP accounting.

**Replication tier (R).** R does not add a fifth claim. It re-runs the C1–C3 comparisons on open-weight models, and C4 at small scale (≤ 3B, fully trainable), to test whether the conclusions from synthetic models carry over (§5.5).

## 4. Shared infrastructure

### 4.0 Compute envelope

Everything runs on one local machine. That sets three tiers:

| Tier | Size | What is allowed | Used by |
|---|---|---|---|
| **Small from-scratch** | ≤ ~50M | Full training, large sweeps (hundreds of runs) | E1, E2, E3 |
| **Mid from-scratch** | ~100M–400M (default); 1–3B (ceiling, few runs) | Full pretraining + SFT + RL | E4; scale check on E1/E3 |
| **Open-weight** | Up to 26B dense / 40B MoE | Inference, probes, activation steering, LoRA/QLoRA | R (C1–C3) |
| **Open-weight, small** | ≤ ~3B | Full fine-tuning and RL | R (C4) |

Consequences for the design:
- **The decisive tiers don't need scale.** The C1 theory is about depth vs. k, not parameter count, and A5/Z60 are learnable at a few million parameters. E1 is a sweep of many small runs, which fits the machine well.
- **E4 is capped at ≤ 3B.** RL results at this scale may not carry over to frontier RL. That is stated as a scope limit, not hidden. The open-weight C4 arm (§5.5) is the partial check.
- **No full training above 3B.** The C1 analogue on large open models is limited to LoRA/QLoRA and steering vectors. That is the best weight change *we* can find, a lower bound on what the best weight change could do. The from-scratch tier is where the upper bound is tested.
- **Budgets are in machine-hours** on this machine and are reported alongside FLOPs.

### 4.1 Task suite

Each task is defined by its computational class, so a result supports a claim about that *class*, not about "reasoning" in general.

| ID | Task | Complexity | Role |
|---|---|---|---|
| **T1** | **A5 word problem:** product of k elements of A5 (60 answers) | NC¹-complete | Core serial task. Direct depth must grow ~log k |
| **T2** | **Z60 word problem:** same format, same 60 answers, same lengths | TC⁰ (abelian) | Matched control. Identical tables and format, only serial composition differs (pairing from Merrill et al., *Illusion of State*) |
| **T3** | **k-hop fact composition:** synthetic world, each fact learned from its own document, questions chain k relations | Composition over parametric memory | Purest test of "all the right neurons are in there." Prior: latent 2-hop fails on facts learned separately (Balesni et al.) |
| **T4** | **Counterfactual state machine (CSM):** random automaton whose rules are given in context (e.g. inverted logic tables), simulate k steps | NC¹-hard when the transition monoid is non-solvable | Contamination-free bridge task for real models. Supports instance-level ΔW (demonstrations available) |
| **T5** | **Circuit value problem:** evaluate a Boolean circuit of depth k | P-complete | **Stretch.** The regime where even log-depth unrolling fails (unless P = NC), so a class-level ΔW costs as much as CoT |

Variants with a large answer space (≥10⁴ answers) of T3 and T4 are used for E4. With 60 answers, pass@1024 can be won by guessing.

### 4.2 Novelty taxonomy (fixed before any run)

- **N1:** new instance of a seen template (standard benchmark novelty).
- **N2:** longer or deeper than anything in training (train k ≤ 8, test k ∈ 12–32).
- **N3:** new combination of seen parts. Every fact and relation appears in training, but some relation pairs never co-occur in training chains.
- **N4:** a strategy never demonstrated, e.g. instances that need backtracking when every training trace chains forward.

**Headline bar: N4.** H_A counts as falsified on C3 only if CoT beats direct answering at N4. N2 and N3 are reported as secondary results. They show *where* any CoT advantage stops, but they don't decide the verdict.

N4 needs careful construction, because "a strategy never demonstrated" has to be checkable:
- **From-scratch tier:** strategies are explicit and enumerable, so absence from training is verifiable. Examples: training traces only chain forward, test items need backtracking. Or training traces only use direct application, test items need case-splitting. The held-out strategy must be expressible with the same token vocabulary.
- **Open-weight tier:** absence from pretraining can't be verified. N4 there is *operational*: a strategy that the model's own traces never show on the in-distribution split of the same task. R results at N4 are therefore reported as suggestive only.

### 4.3 Models

- **From scratch, small (E1–E3):** decoder-only transformers with 1–12 layers, d ∈ {128, 256, 512} (≤ ~50M parameters), plus deep-narrow vs. shallow-wide pairs matched on parameter count. Positional encoding is treated as a nuisance factor (RoPE and NoPE at minimum), because length generalisation is very sensitive to it.
- **From scratch, mid (E4; scale check):** ~100M, ~400M and, budget permitting, one ~1B configuration. These are pretrained on the controlled world, then SFT and RL. One E1/E3 cell is re-run at ~400M to check that small-model conclusions don't flip with scale.
- **Open-weight (replication tier), two families:**
  - **Qwen** (latest 3.x release; coding/math focus).
  - **Gemma 4** (general reasoning and agentic focus).

  Each family uses a size ladder of ≥ 3 points: at least one ≤ 3B (fully trainable, used for C4), one mid-size, and one at the ceiling (≤ 26B dense, or ≤ 40B MoE). Exact checkpoints are fixed in Phase 0 and recorded, including whether base and instruction/thinking variants are both available. Why two families: if a result is about architecture (C1/C2), it should hold in both. If it differs between a coding-focused and a general-reasoning-focused post-training recipe, that points to training (C4 territory). §5.5 sets out how family differences are read.

### 4.4 Fairness rules

1. **Equal training budget per arm**, each arm with its own hyperparameter search. A weak direct baseline would make CoT look magical, so the direct arm gets curriculum training and stepwise internalisation.
2. **Two compute ledgers.** Training FLOPs and inference FLOPs per correct answer are both reported, so "CoT wins" can't hide a 100× inference cost.
3. **Generous output caps and only solvable instances.** Truncation and unsolvable items can look like reasoning collapse, which was the core dispute over *The Illusion of Thinking*.
4. **≥ 3 seeds.** Bootstrap CIs over seeds and instances for all headline numbers.

### 4.5 Primary metrics

- **k\***: the largest k with accuracy ≥ 90%. Also chance-normalised accuracy curves fitted against log k.
- **FLOPs per correct answer.**
- **Per-step reliability p:** single-step accuracy measured inside CoT traces.
- **Coverage@n:** the set of problems solved at least once in n samples (E4).

---

## 5. Experiments

### 5.1 E1: Can weights replace the loop? (tests C1)

**Arms** (each trained separately, equal budget):

| Arm | Description | What it isolates |
|---|---|---|
| D | Direct answer, supervised on (question, answer) with curriculum | The strongest class-level ΔW: gradient descent searching for exactly the "right weights" |
| D-int | Direct answer via stepwise CoT internalisation (Deng et al. 2024) | Best known method for compressing CoT into weights |
| F | Filler tokens: as many content-free positions as CoT uses | More forward passes without feeding results back (Pfau et al.) |
| CoT | One running-state token per step | Token-space recurrence |
| L | (**Stretch**) Latent recurrence (Coconut / recurrent-depth) | Recurrence without words. If L ≈ CoT, the words were wasted but the computation wasn't |
| W-TTC | (T4 only) Per-instance test-time training on in-context demonstrations, FLOP-matched to CoT | Instance-level ΔW: test-time compute in weight space instead of token space |

**Sweeps.** Tasks T1–T4 (T5 stretch). k from 4 to ~1,000, trained **in-distribution over the full k range** so that length extrapolation stays in E3. Depth 1–12. Width varied at matched parameter count. All E1 models are ≤ ~50M parameters. One T1 cell (best depth for D and CoT) is re-run at ~400M as a scale check.

**Predictions:**

| Observable | H_A predicts | H_C predicts |
|---|---|---|
| k\*(best of D, D-int) vs. k\*(CoT) on T1 | Gap ≈ 0 at all depths | Gap opens. Direct k\* bounded by depth |
| T1 vs. T2 at the same depth | Same behaviour | Direct fails on A5, succeeds on Z60 |
| Depth vs. width at matched parameters (T1) | Interchangeable | Only depth moves k\*, with log k\* ≈ linear in depth |
| F vs. CoT on T1 | F ≈ CoT (any extra tokens help) | F ≈ D (no serial depth added) |
| W-TTC vs. CoT at matched FLOPs (T4) | W-TTC ≥ CoT | Both are TTC. Ranking is an efficiency question, not a test of H_A |

**Decision rule (fixed in advance):**

- **H_A survives C1** if, on T1, max(D, D-int) reaches k\* ≥ 0.8 × k\*(CoT) at every depth, across widths.
- **H_A is falsified on C1** for serial tasks if all three hold:
  1. Direct k\* on T1 is bounded and scales with depth, not width.
  2. Direct reaches high k\* on T2 at the same depth (so the failure is about expressivity, not learnability).
  3. CoT k\* exceeds direct k\* outside the CIs.
- **Inconclusive** if direct also fails on T2. A failure on the control means we are measuring learnability, not expressivity.
  - *Known risk:* Z60 contains a mod-2 component, and parity-like functions are hard for SGD at long lengths. Mitigations are curriculum training and a backup abelian control of odd order and similar size, e.g. Z₆₃. Every abelian group of order 60 has a factor of 2, so an exact size match isn't possible.

**Expected nuance.** For A5, direct depth only needs to grow with log k. H_A partly survives there, at the cost of sizing the model's depth for the worst case. T5 (stretch) would show the regime where it doesn't survive. If T5 isn't run, the C1 verdict is explicitly limited to NC¹-type serial tasks.

### 5.2 E2: In a model where CoT helps, what is the CoT doing? (tests C2)

Uses the trained CoT models from E1 (and the open models in R). Weights are frozen.

| Intervention | H_A (steering) predicts | H_C (computation) predicts |
|---|---|---|
| **State corruption:** replace the running state at step j with a different valid state (Lanham et al. 2023) | Answer unchanged, or degrades at random | Answer = correct result *continuing from the corrupted state* |
| **Foreign or shuffled CoT:** a valid trace from a different instance, or this instance's steps shuffled | Retains much of the CoT benefit (generic "reasoning mode") | Benefit collapses to the direct level |
| **Early-answer probe:** linear probe for the final answer at the last question token, before any CoT | Decodable | Not decodable once k > k\*(direct) |
| **Steering substitution:** best class-level steering vector or soft prompt optimised for direct answers, applied to the CoT model | Recovers most of the CoT gain | Recovers the gain only for k ≤ k\*(direct) |
| **Compounding:** CoT accuracy vs. per-step reliability p | No particular relation | Accuracy ≈ pᵏ (or better, if there is visible error correction) |

**Decision rule.** H_A survives C2 if corruption-following is ≤ 20% (i.e. the corrupted state isn't propagated) *and* foreign CoT retains ≥ 50% of the CoT gain. H_A is falsified on C2 if corruption-following is ≥ 80% *and* foreign CoT retains ≤ 10% of the gain. Anything in between is reported as mixed, broken down by k.

**Why C2 is separate from C1.** A model can need CoT in principle (C1) and still, on a task inside its single-pass capacity, use CoT only as steering. E2 reports results separately for k below and above k\*(direct), which gives exactly that split.

### 5.3 E3: Does reasoning extrapolate? (tests C3)

Same tasks and arms (D, D-int, CoT; L as stretch). Train at N1 coverage. Test at N1–N4. Main focus is T3 and T4, where N3 and N4 splits are cleanest to build.

- **Metric:** the OOD retention ratio. Chance-normalised accuracy at N_i divided by accuracy at N1, for CoT and for direct.
- **H_A predicts** CoT's advantage over direct shrinks to ≈ 0 by N4. **H_C predicts** CoT keeps a significant advantage at N4. Our own prior is that CoT's advantage survives N2 and N3 but not N4, i.e. that H_A survives C3 under the N4 bar.
- **Pre-registered:** the CoT format and the positional encoding, with RoPE and NoPE reported separately. Otherwise E3 risks measuring positional-encoding artefacts.
- **Decision rule (headline, N4):** H_A is falsified on C3 if, at N4, CoT retention minus direct retention > 0, with the 95% CI excluding 0, across ≥ 2 positional encodings. N2 and N3 are evaluated with the same rule and reported as secondary.
- **Floor rule:** if both CoT and direct are at chance at N4, C3 resolves to **A (floor)**. That is consistent with H_A, but weak evidence, because the task may simply be too hard at this model scale. In that case the N4 split is re-run at ~400M before the verdict is final.
- **Positive control for N4:** a variant where the held-out strategy *is* demonstrated in a small fraction of training traces. If CoT can't learn the strategy even when shown it, an N4 failure says nothing about extrapolation.

### 5.4 E4: Does RL create capability or select it? (tests C4)

**Protocol:**

1. Pretrain in the controlled world (T3 and T4 with large answer spaces), recording coverage exactly. Models at ~100M and ~400M (main), plus ~1B if budget allows. Pretraining headroom is varied by stopping at different token counts.
2. SFT warm-up on CoT traces.
3. RL with verifiable reward (GRPO or similar). The main sweep variable is the **edge of competence**: RL data binned by the base model's pass rate (0%, 1–10%, 10–50%, 50–90%). The secondary variable is pretraining headroom.
4. Matched-data controls:
   - SFT on the same problems, which separates RL from simply seeing the data (Yuan et al.).
   - Steering-based elicitation of the base model (Venhoff et al.), which measures the share of the RL gain that can be recovered without training.
5. Evaluate pass@n for n up to 4,096 on held-out problems at N1–N4. At ≤ 400M this is cheap enough to run on a held-out set of ~500 problems per bin.

**Metrics:**

- The **novel-solve set**: problems the RL model solves at pass@1 ≥ 50% that the base model never solves in 4,096 samples.
- Pass@n crossover point (Yue et al.).
- Fraction of the gap recovered by steering.

**Decision rule.** H_A survives C4 if the novel-solve set is not larger than in a shuffled-reward control in any edge-of-competence bin. H_A is falsified on C4 if the novel-solve set is significantly non-empty in at least one bin, and the matched SFT control does not produce it.

**Prior evidence:**

- *For H_A:* Yue et al. (pass@k crossover), and Venhoff et al. (steering recovers ~76% of the gap to RL thinking models).
- *Against H_A:* Yuan et al. (RL learns unseen compositions where next-token training doesn't), and Zhang et al. (gains appear only with pretraining headroom and edge-of-competence data).

### 5.5 Replication tier R (external validity for C1–C4)

Two families, Qwen (coding/math focus) and Gemma 4 (general reasoning and agentic focus), each with a ≥ 3-point size ladder (§4.3). Tasks are freshly generated T4 (CSM) instances and T3-style instances built on fictional entities given in context. Settings are identical across families: same prompts, same token budgets, same answer-extraction parser.

**No-think arm.** If a model has a native thinking toggle, it is used. If not, no-think means answer-forcing: the answer prefix is prefilled so the answer token comes immediately. The method is recorded per model, and both methods are run on any model that supports both, to check they agree.

- **C1 analogue (≤ 26B dense / 40B MoE):** think vs. no-think vs. no-think + QLoRA trained for direct answers vs. no-think + steering vector. LoRA and steering budgets are equal and tuned per size. This is a *lower bound* on the best weight change (§4.0).
- **C2 analogue:** corruption, foreign-CoT and early-answer probes on thinking traces. Probes need activations, so they run on any size that fits for inference.
- **C3 analogue:** CSM rule depth beyond the demonstration lengths (N2), held-out rule combinations (N3), and operational N4 (§4.2, suggestive only).
- **C4 analogue (≤ 3B, both families):** take the small *base* checkpoint and run the E4 protocol (RL vs. matched SFT vs. steering, pass@n up to 1,024) on T3/T4. Where the family ships an official thinking variant at the same size, compare it with the base model at pass@n as an extra Yue-style data point.
- **Scale:** measure per-step reliability p across each size ladder and test whether pᵏ compounding alone explains why "larger models benefit disproportionately" from reasoning.

**How family differences are read** (fixed in advance):

| Pattern | Reading |
|---|---|
| Same C1/C2 verdict in both families | Result is about the architecture and inference procedure, not one training recipe. Strongest external support |
| C1/C2 differ by family, C4 differs the same way | Evidence that the CoT benefit depends on what post-training instilled, which points towards C4 (training) as the operative factor |
| Differences only on task-type (e.g. Qwen better at CSM, Gemma at k-hop) but same CoT-vs-direct gap | Capability-level difference. Doesn't bear on H_A |

Family is an observational factor (we don't control the recipes), so family differences are reported as correlational, never as a causal test of C4.

R can **contradict** synthetic findings, which would trigger a scope note. It can't establish novelty on its own, because pretraining data is unknown.

---

## 6. Composite verdict map

Each claim resolves to **A** (H_A survives), **C** (H_A falsified) or **?** (inconclusive). The combinations map to distinct positions. The most informative ones:

| C1 | C2 | C3 | C4 | Position |
|---|---|---|---|---|
| A | A | A | A | **H_A in full.** Reasoning is expensive steering, and RL only selects |
| C | C | A (N4; C at N2/N3) | A | **"Loop, not magic."** Tokens are real computation and extend reach to longer and recombined problems, but not to new strategies. RL mostly selects. *(Our prior)* |
| C | A (k ≤ k\*) / C (k > k\*) | – | – | **Regime split.** Tokens are wasted below single-pass capacity and necessary above it. Most everyday reasoning spend may sit below it |
| C | C | A | A | **Computation without extrapolation.** CoT executes known algorithms more deeply but doesn't generalise beyond training coverage |
| A | – | – | C | **Training matters, tokens don't.** RL creates capability that can then be distilled into a single pass |
| C | C | C | C | **H_C in full.** Tokens compute, CoT reaches new strategies, and RL creates capability. H_A rejected on every claim |

Results are reported per task class (T1–T5). A verdict of "C on T1, A on T2" is itself a finding: it says which problem classes reasoning spend is wasted on.

## 7. Cross-cutting threats to validity

| Threat | Mitigation |
|---|---|
| Learnability mistaken for expressivity | Z60 control, curriculum, backup abelian control, and a depth-vs-width test at matched parameters |
| Weak direct baseline | Separate hyperparameter search, internalisation arm, equal training budget |
| Fake collapse (length caps, unsolvable items) | Generous caps, solvable-only generation, caps reported per run |
| Positional-encoding artefacts in length generalisation | PE as an explicit factor (RoPE / NoPE) |
| Guessing inflates pass@n | Large answer spaces for E4. Chance-normalised metrics everywhere |
| Contamination in real models | Instances generated at runtime with counterfactual rules (T4). Decisive claims rest on from-scratch models only |
| Small-model results don't transfer | Tier R across two families, a ~400M scale check on E1/E3, and framing conclusions by complexity class rather than model size |
| E4 scale limit (≤ 3B RL) | Stated as a scope limit. Small open-weight C4 arm as a partial check against a real pretraining distribution |
| Weight-space arms on big models are weak (QLoRA only) | Treated as a lower bound. The upper-bound test of C1 is the from-scratch tier, where weights are trained fully |
| Family confound in R (recipe, data, tokenizer all differ) | Family treated as observational. Pre-registered reading table (§5.5) |
| N4 floor effect at small scale | Floor rule, positive control, and a ~400M re-run (§5.3) |
| Forking paths | Decision rules and thresholds in §5 fixed before runs, and this document versioned before Phase 1 |

## 8. Decisions needed before Phase 1

**Resolved in v2:**
- Novelty bar for C3: **N4** (§4.2, §5.3).
- T5 (circuit value) and arm L (latent recurrence): **stretch**.
- Open-weight families: **Qwen + Gemma 4**, two-pronged (§4.3, §5.5).

**Still open:**
1. **Thresholds:** confirm the 0.8 × k\* (C1) and 20% / 80% corruption-following (C2) cutoffs.
2. **Exact checkpoints** for each size ladder, and whether each family's base checkpoints are released at the ≤ 3B size (needed for the C4 analogue).
3. **Whether to spend budget on the ~1B E4 configuration** or on more seeds at ~400M.

## 9. Phasing and deliverables

| Phase | Content | Exit criterion / gate |
|---|---|---|
| 0: Infrastructure | Generators for T1–T4 (T5 stub), training harness for all core arms, FLOP and machine-hour accounting, eval and probing tools. Pilot at depths {2, 4}. Fix open-weight checkpoints and confirm each fits for inference | D and CoT reach ≥ 99% single-step accuracy. Z60 learnable by D at small depth (otherwise switch control). Throughput measured for each tier |
| 1: E1 | Full depth × width × k sweep on T1–T3 (+T4) | Resolve C1 per task class |
| 2: E2 + E3 | Reuse E1 checkpoints. Interventions and novelty splits | Resolve C2 and C3 |
| 3: E4 | Controlled pretraining (~100M, ~400M; ~1B optional), then SFT/RL with edge-of-competence sweep | Resolve C4 |
| 4: R | Qwen + Gemma replication of E1–E3 on T3/T4 up to 26B dense / 40B MoE; C4 analogue at ≤ 3B | Consistency check, family reading (§5.5), scope statement |
| 5: Stretch | T5 (circuit value), arm L (latent recurrence) | Extend C1 beyond NC¹; test words vs. latent recurrence |

**Rough compute** (estimates, to be replaced by measured throughput after Phase 0):
- **E1:** 4 core arms (D, D-int, F, CoT) × 7 depths × 3 widths × 3 seeds × 4 tasks ≈ 1,000 runs of ≤ 50M models. This is the bulk of the run count but each run is small. If throughput is short, cut widths to 2 and run T4 at 3 depths only.
- **E2, E3:** mostly evaluation on E1 checkpoints, plus a few N1-only training runs for E3 and one ~400M scale check.
- **E4:** the most expensive phase per run. A handful of ~100M/~400M pretraining runs, then RL across 4 edge-of-competence bins × 3 seeds, then pass@4,096 evaluation.
- **R:** inference-dominated. Thinking traces on 26B dense / 40B MoE models are the main cost, so pass@n there is capped (e.g. n ≤ 64). QLoRA is run on the mid-size and ceiling models, full RL on the ≤ 3B models.

**Deliverables:** an open task-generator library, the pre-registration (this document, frozen), per-claim result reports with the verdict map, and a paper.

## 10. Related work

Taken from the notes in v0. **Citations marked † are recent or unverified and should be checked before they are used in writing.**

- **Expressivity:** Merrill & Sabharwal (transformers in TC⁰; CoT expressivity). Feng et al. 2023. Li, Liu, Zhou & Ma 2024 (CoT for inherently serial problems). Merrill et al., *The Illusion of State* (A5 vs. Z60).
- **State tracking mechanisms:** Li, Guo & Andreas, *(How) Do Language Models Track State?*
- **Internalisation, filler, latent reasoning:** Deng et al. 2024 (implicit CoT). Pfau et al. 2024 (filler tokens). Coconut (Hao et al.). Recurrent-depth models. † 2026 frontier filler-token study.
- **Faithfulness and corruption:** Lanham et al. 2023.
- **Latent multi-hop:** Balesni et al. (two-hop latent reasoning). † Greenblatt (2- and 3-hop latent reasoning; no-CoT time horizons). † *Think Fast: Estimating No-CoT Time Horizons*.
- **RL capability vs. selection:** Yue et al. (*Does RL Really Incentivize…*). Venhoff et al. (*Base Models Know How to Reason…*). Yuan et al. (*From f(x) and g(x) to f(g(x))*). Zhang et al. (pre-, mid- and RL training interplay).
- **Collapse disputes:** *The Illusion of Thinking* and its rebuttals.
- **Motivating context:** † OpenAI model's reported disproof of the Erdős unit-distance conjecture (May 2026), and the write-up by Alon, Bloom, Gowers, Litt & Sawin. † Opus 4.5 no-CoT math horizon figures.
