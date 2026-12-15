# Methods, definitions and formulae

*Companion to `runs_master.md` (every run), `evals.md` (eval-only results and B-C6), `fits.md` (every fit and summary statistic), and `literature.md` (citations). Code references are to `src/ttc_reasoning/strand_b/`.*

---

## 1. The task: word problems over finite groups

### 1.1 Definition

Fix a finite group G with multiplication table T. A **word** of length k is a sequence x₁ … x_k of elements of G, drawn i.i.d. uniformly. The model must output the product

  y = x₁ · x₂ · ⋯ · x_k ∈ G.

The **running products** (states) are s₀ = e and s_t = s_{t−1} · x_t, so y = s_k. Each step is one table lookup; the difficulty is composing k of them. Every word is freshly sampled, so there is no fixed training set and no train/test overlap (`tasks/word_problem.py`).

### 1.2 The groups

| Group | Order | Structure | Word problem | How built (`tasks/groups.py`) |
|---|---|---|---|---|
| Z60 | 60 | abelian (cyclic) | in TC⁰ (iterated addition mod 60) | (a + b) mod 60 |
| S4 | 24 | solvable, non-abelian; derived series S4 ▷ A4 ▷ V4 ▷ 1 | in ACC⁰ (Barrington & Thérien 1988) | permutations of 4 points |
| A5 | 60 | simple, non-solvable | NC¹-complete (Barrington 1989) | even permutations of 5 points |
| PSL(2,7) | 168 | simple, non-solvable | NC¹-complete | as GL(3,2), the invertible 3×3 matrices over F₂ |

Permutation products are "apply a, then b": (a · b)(i) = b(a(i)). The derived series of S4 and the order and non-solvability of PSL(2,7) were checked in code.

Z60 and A5 have the same number of elements. The answer space, vocabulary and token format are therefore identical, and only the multiplication table differs. That is the point of the A5/Z60 control (Merrill, Petty & Sabharwal 2024).

### 1.3 Complexity background (definitions used in the write-up)

- **TC⁰**: Boolean circuits of constant depth and polynomial size with unbounded fan-in AND, OR, NOT and MAJORITY gates.
- **ACC⁰**: the same, with MOD_m gates in place of MAJORITY. ACC⁰ ⊆ TC⁰.
- **NC¹**: circuits of O(log n) depth and polynomial size with fan-in-2 gates. TC⁰ ⊆ NC¹; whether the inclusion is strict is open.
- **Solvable group**: its derived series G ▷ [G,G] ▷ … reaches the trivial group. Abelian groups and S4 are solvable; A5 and PSL(2,7) are not.
- **Barrington (1989)**: the word problem of any non-solvable finite group is NC¹-complete. Hence, unless TC⁰ = NC¹, no constant-depth threshold circuit family solves it for all k.
- **Barrington & Thérien (1988)**: the word problem of any solvable group is in ACC⁰, so constant-depth solutions exist.
- **Transformers**: fixed-depth transformers with log-precision arithmetic are in (uniform) TC⁰ (Merrill & Sabharwal 2023, 2024). With T steps of chain of thought they can simulate T steps of serial computation; poly(n) steps reach P (Merrill & Sabharwal 2024; Feng et al. 2023; Li, Liu, Zhou & Ma 2024).
- **Depth Θ(log n) suffices** for A5-type word problems (Merrill & Sabharwal 2025). So the predicted shape is "k\* grows exponentially in depth", i.e. log₂ k\* is linear in L, and that is what the depth fits test.

**Bounds logic.** A model that reaches k proves that its size suffices for k. A model that fails proves nothing about the minimum size without the TC⁰ ≠ NC¹ assumption, and even then only asymptotically. A finite-k failure at fixed depth is evidence about what training finds, not about what exists.

### 1.4 Token formats (example)

Vocabulary: element ids 0 … |G|−1, then PAD, BOS, SEP, EOS, FILL. For A5 that is BOS = 61, SEP = 62, EOS = 63, FILL = 64.

The example word has k = 4 and A5 ids 17, 42, 5, 33. As permutations (images of 0…4) these are (1,2,4,0,3), (3,2,0,4,1), (0,2,4,3,1) and (2,4,0,3,1).

| t | x_t | s_t = s_{t−1} · x_t | s_t as a permutation |
|---|---|---|---|
| 1 | 17 | 17 | (1,2,4,0,3) |
| 2 | 42 | 24 | (2,0,1,3,4) |
| 3 | 5 | 49 | (4,0,2,3,1) |
| 4 | 33 | 15 | (1,2,0,3,4) = y |

Check of step 2: (1,2,4,0,3) then (3,2,0,4,1) maps 0→1→2, 1→2→0, 2→4→1, 3→0→3, 4→3→4, giving (2,0,1,3,4).

The same word under Z60 has states 17, 59, 4, 37 (sums mod 60).

| Format | Sequence (supervised part after the bar) | Answer read from |
|---|---|---|
| direct | `BOS 17 42 5 33 SEP` ‖ `15 EOS` | logit at SEP, one forward pass |
| dense | as direct; in addition, the label at input position t is s_t (17, 24, 49, 15) | logit at SEP, one forward pass |
| filler | `BOS 17 42 5 33 SEP` ‖ `FILL FILL FILL FILL 15 EOS` | logit at the last FILL, one forward pass (FILL is input, not generated) |
| cot | `BOS 17 42 5 33 SEP` ‖ `17 24 49 15 EOS` | last of k greedily generated tokens |
| cot_echo | `BOS 17 42 5 33 SEP` ‖ `17 17 42 24 5 49 33 15 EOS` | last of 2k greedily generated tokens |
| fill_states | inputs `BOS 17 42 5 33 SEP FILL FILL FILL FILL`; labels from SEP on: `17 24 49 15 EOS` | the k-th output position, one forward pass (no state is fed back) |
| copy | `BOS 17 42 5 33 SEP` ‖ `17 42 5 33 15 EOS` | last of k + 1 greedily generated tokens |
| think_echo | `BOS 17 42 5 33 SEP FILL` ‖ `17 17 42 24 5 49 33 15 EOS` (the FILL tag is given, not predicted) | last of 2k greedily generated tokens |

The loss is cross-entropy on the supervised positions only: after SEP for all formats, plus the input positions for dense.

**Why two CoT formats.** In `cot`, writing s_t needs x_t, which sits k+1 positions back. That long-range lookup is a nuisance difficulty, not the composition under test. In `cot_echo` the model first copies x_t and then composes locally. The pre-registered CoT arm is scored as the better of the two formats per cell (proposal §6.4).

**Format controls (3 Dec, `configs/strand_b/format_controls/`).** `fill_states` has the length, the loss positions and the labels of `cot`, but its inputs after SEP are FILL, so no state is read back. `copy` has a long supervised output without intermediate states. **`both`** (`train/both.py`) is one model trained on `direct` and `think_echo`: each step has 8192 tokens of each mode (16 384 in total), each mode has its own k_cur, and the stopping rule is shared ("advance" = either mode advanced; a mode that passes at the cap is complete but stays in the batch). The final weights are scored in both modes, so the difference is the effect of the trace at inference with the weights fixed. `b3_direct8k` trains direct alone on 8192 tokens per step at 4× patience, the direct half of `both`. These runs log no periodic accuracy curves (`monitor: false`), so they are not in `figures/by_arch/`.

**D-int** (`train/dint.py`, after Deng, Choi & Shieber 2024). D-int starts from the CoT checkpoint of the same cell and deletes the first m steps of the chain, so `cot` loses s₁…s_m and `cot_echo` loses the pairs (x_i, s_i) for i ≤ m. m follows the same curriculum and stopping rule as k in §2.2, and the optimiser is reset at each advance. Once m ≥ k the sequence is the direct format, and k\* is scored exactly as for direct. D-int receives the parent's CoT training plus its own, so it gets more training than D.

---

## 2. Models and training

### 2.1 Architectures

- **Tier X / M** (`models/transformer.py`): decoder-only transformer with pre-LayerNorm, GELU MLP (4× width) and no dropout. Positional encoding is RoPE (base 10⁴) or NoPE (no positional signal beyond the causal mask), as a pre-registered factor.
  - Head count and head width can be set independently of d_model, which gives the "heads at fixed attention parameters" cells.
  - Tier X covers 0.2–6.3M parameters; Tier M is L32 d384 (≈ 57M) and L12 d640 (≈ 59M).
- **Loops (B-loop).** n_unique distinct blocks are applied cyclically for L block applications, and the input embedding is re-added at the start of every loop after the first.
  - Optional training with a random loop count r ~ U{r₀/2, …, 2r₀}.
  - At final evaluation every looped model is also run at 0.5×, 1×, 2× and 4× its trained loop count.
- **Tier P** (`models/pretrained.py`): Hugging Face decoders, fully fine-tuned in bf16 with fp32 master weights.
  - Models: Qwen3-0.6B-Base, Qwen3-1.7B-Base, Llama-3.2-1B and SmolLM2-360M.
  - Group elements and specials are mapped to existing single tokens of the model's vocabulary, so the format is unchanged.
  - `init: random` gives the same configuration with random weights.

### 2.2 Training protocol (identical for every arm, tier and group)

- **Data.** Each step draws a fresh batch of words with lengths uniform on [1, k_cur]. The batch size is ⌊tokens_per_batch / seq_len(k_cur)⌋ (≥ 8), with 16,384 tokens per batch for most grids.
- **Optimiser.** AdamW with weight decay 0.01 and gradient clipping at 1.0. Linear warmup over 200 steps, then a **constant** learning rate: 10⁻³ at Tier X, 3·10⁻⁴ at Tier M, and searched once per model at Tier P. The rate is constant because a decaying schedule starves the late curriculum stages.
- **Length curriculum.** k_cur starts at 2. Every `eval_every` steps, accuracy at k_cur is measured on fresh samples. If it is ≥ 0.95, k_cur ← min(k_train_max, ⌈1.5 · k_cur⌉) and the learning rate resets to its base value.
- **Stopping rule.** The stop reason is recorded in `final.json`.
  - **complete**: accuracy at k_train_max (the *cap*) reached 0.95.
  - **plateau**: no advance for `stage_patience` steps (6000 at Tier X, 3000 at Tier P). The run then gets two further windows of `lr_drop_patience` steps (3000), each at the learning rate × 0.2. Plateau is declared only if none of these advances. The drops separate "cannot learn this k" from "learning rate too high to settle".
  - **budget / tokens / time**: a step, token or wall-clock cap was reached while the run was still eligible to advance. This happens at Tier P/M, which have a 3·10⁸-token cap per leg, and with cloud cost guards.
- **Continuations** (`init_from`) restart from the weights with a fresh optimiser and schedule. Cumulative tokens are reported.

### 2.4 Seeds, hardware and software (`eval/provenance.py`, `provenance.md`)

- **Seed.** The config's `seed` (0, 1, 2 in every grid; the `_s<seed>` suffix of the run name) is passed to `seed_everything` (Python, NumPy, torch, `PYTHONHASHSEED`) before model initialisation and seeds the training data stream (`seed + 1` seeds the loop-count stream of random-count loop cells). The curriculum check at k_cur uses seed = step, periodic evaluations seed 10 000 + step, the final evaluation seed 999 999, so evaluation sets are identical across runs and seeds. A resume restores the data-stream RNG state from the checkpoint. Training is not bitwise reproducible across machines (T2).
- **Machines.** Five: a MacBook Pro M4 Pro (MPS, local), a MacBook Pro M1 Pro 32 GB (MPS, local; the 9 `bc6a_t4_patience4` runs, the review-round A5 seed pairs and dense 4×, and the 7 cross-training `blend` runs), and RunPod pods with an RTX PRO 6000 Blackwell 96 GB, an RTX 4090 24 GB or an RTX 5090 (CUDA). Of 847 finished training runs (3 Dec): 341 M4 Pro, 25 M1 Pro, 307 RTX PRO 6000, 104 RTX 4090, 70 RTX 5090 (counts include audit and pilot cells outside `runs_master.md`). Two E3 cells (A5 L24 / L32 s0, cap 512) started on the M4 Pro and were moved to an RTX PRO 6000 pod from their checkpoints (steps 90 000 and 179 000). Four `b2_d64_heads` cells started on the M1 Pro and finished on the RTX 5090 from their checkpoints. All 54 format-control runs (`b3_*`) ran on one RTX 5090 pod on 3 Dec, up to 8 at a time. Every eval-only output (stitching, probes, interventions, length extrapolation, fixed point, layer geometry, format re-scoring) was computed on the M4 Pro.
- **Software.** torch 2.15.0 (MPS) and 2.15.0+cu132 (CUDA 13.2, driver 595.112.07) on Python 3.14 everywhere; the RTX 5090's torch build is recorded in `env.jsonl` for the `b2_d64_heads` and `b3_*` runs and assumed from the shared setup script for the earlier ones (setup output not kept).
- **How it is known.** Runs before 30 Nov carry no environment record. Hardware was reconstructed from the grid logs (root path `/workspace/...` on pods vs. the local checkout, queue name → pod GPU), launch scripts and session transcripts: 717 runs from a log line, 40 inferred from the launch script or the absence of any local log (marked `*` in the `hw` column). From 30 Nov the grid writes `<run>/env.jsonl` at every start and resume (host, chip or GPU, torch, CUDA, Python, git commit, seed, step), which `provenance.py` prefers over logs.

### 2.3 Status of a run (`eval/results_table.py`)

| status | condition | what k\* means |
|---|---|---|
| estimate | stopped on plateau (or complete with k\* < cap) | point estimate on the grid |
| censored | k\* = cap | true k\* ≥ cap |
| lower_bound | stopped on a budget, token or time cap below the cap | true k\* ≥ reported k\* |

Tables mark censored and lower-bound values with `≥`.

**What "estimate" does not mean.** A plateau stop is a property of the protocol, not of the model. With 4× `stage_patience` and `lr_drop_patience` (24000 / 12000 steps, 400k-step budget; `b1_patience4`), A5 and S4 cells that had stopped on plateau moved 2–5 grid steps (A5 L16 64 → ≥ 128; S4 L16 32 → ≥ 128), PSL(2,7) cells at most one (`fits.md` F6). At Tier P the same holds across continuation legs (Qwen3-0.6B s0: plateau at 16, then 48 after four more legs). An `estimate` is therefore the k\* reached under the stated budget and patience. It is a lower bound on what the architecture can learn, and comparisons are only valid between cells trained under the same rule.

---

## 3. Measurement

### 3.1 Accuracy at k (`eval/kstar.py`)

acc(k) is the fraction of n fresh words of length k answered correctly:

- **direct, dense, filler**: argmax over the |G| element logits at the answer position, one forward pass;
- **cot, cot_echo**: greedy generation of all k (or 2k) post-SEP tokens; the answer is the last generated token. No teacher forcing is used for accuracy.

n = 512 at Tier X/M and 256 at Tier P. The final evaluation uses a fixed evaluation seed (999 999), distinct from the training stream, on the full k grid

  1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128 (extended to 192, 256, 384, 512, … where the cap is higher).

### 3.2 k\*

  k\* = max { k ∈ grid : acc(k′) ≥ 0.9 for every grid k′ ≤ k } (0 if acc(1) < 0.9).

This is the same contiguous 0.9 rule as He et al.'s tracked prefix t\* (2026, App. G), but applied to final-answer accuracy at length k, not per-position accuracy. Merrill & Sabharwal (2025) use 95% and the best seed.

**k90** is the 0.9 crossing interpolated linearly in log₂ k between the last grid point ≥ 0.9 and the next one.

**Wilson range.** Each grid accuracy gets a 95% Wilson interval with z = 1.96:

  p̃ = (p + z²/2n) / (1 + z²/n), half-width = z·√(p(1−p)/n + z²/4n²) / (1 + z²/n).

k\* is recomputed on the lower and upper ends. The bracket in `runs_master.md` is that range; it is omitted when it equals k\*.

### 3.3 Per-step reliability (CoT arms only)

  p = (1 / (n·k)) Σ_words Σ_t 1[argmax f(prefix with the true s_{<t}) = s_t]

That is, teacher-forced per-step accuracy of the state tokens.

- `step_p` is measured at k = min(16, k_max).
- `step_p_kmax` is measured at the longest evaluated k (from 27 Nov; long-CoT runs only).

Teacher forcing supplies the correct previous state, so p tests the step given the true history, including the lookup of x_t in plain `cot`. It does not test error accumulation. Under independence, the accuracy expected from compounding alone is p^k.

### 3.4 Tier P and stitching evaluation

- **Stitching (zero-shot).** For a trained untied model, blocks x…y are run r times: the schedule is 0…y, then (r−1) further passes over x…y, then y+1…L−1. Parameters are unchanged (`eval/stitch.py`).
  - The screen covers every window of width 1, 2 and 4 (and 1 alone at Tier P "w1") with r ∈ {2, 3}, on paired samples.
  - The *confirm* pass re-evaluates 3 screened windows on fresh paired samples (n = 1024) at a finer k grid around the edge.
- **Test-time loops.** Looped models are evaluated at 0.5–4× their trained loop count on the same grid (`loops_k_star`).

### 3.5 Layer geometry (`eval/layer_geometry.py`, eval only)

On n = 256 fresh A5 words in the direct format (k = 8, 24, 64 at Tier X/M; k = 8, 16 at Tier P), at the read-out position. Per layer l: the angular distance arccos(cos(h_{l−1}, h_l))/π, the relative update ‖h_l − h_{l−1}‖/‖h_{l−1}‖ and ‖h_l‖/√d, plus the first two averaged over all positions. h_0 is the input to the block stack; for Tier P models the hidden states come from forward hooks on the decoder layers, before the final norm. Summary: effective layers = (Σ ratio)²/Σ ratio² over layers 2..L. Layer 1 is left out because it updates the near-zero embedding (ratio 5–20). `--base` probes the Hugging Face checkpoint a Tier P run started from, with the run's token map. Looped models are covered by `eval/fixed_point.py` instead.

---

## 4. Statistics (`eval/analysis.py`)

### 4.1 k\* as interval data

k\* lives on a grid and is often censored, so a fit never uses it as a point. Each run contributes an interval on y = log₂ k\*:

| run | interval for y |
|---|---|
| estimate, k\* = g_i | [log₂ g_i, log₂ g_{i+1}): the 0.9 crossing lies between g_i and the next grid point |
| censored (k\* = cap) or lower_bound | [log₂ k\*, ∞) |
| k\* = 0 | (−∞, 0) |

### 4.2 Interval regression

y_r = x_rᵀβ + ε_r with ε_r ~ N(0, σ²), observed only as y_r ∈ [lo_r, hi_r). The likelihood is

  ℓ(β, σ) = Σ_r log[ Φ((hi_r − x_rᵀβ)/σ) − Φ((lo_r − x_rᵀβ)/σ) ].

It is maximised by Nelder–Mead, starting from least squares on interval midpoints. This is Tobit-style regression with both-sided and interval censoring, so censored runs pull the fit upward by the correct amount rather than being dropped or imputed at the cap.

Models used:

- **Depth law (F1)**: log₂ k\* = a + b·L. b is the gain in log₂ k\* per layer, and 2^b is the factor on k\* per added layer.
- **Width (F2)**: log₂ k\* = a + b·L + c·log₂ d. c is the gain per doubling of width, fitted separately for RoPE and NoPE.
- **Parameters vs depth (F3)**: a + b·L, a + c·log₂ P, and a + b·L + c·log₂ P. They are compared by AIC = 2·NLL + 2·(number of β + 1); ΔAIC > 10 is decisive. Spearman ρ of each predictor with k\* is reported alongside. Censored runs enter Spearman at their reported value.

### 4.3 Confidence intervals

- **Fit coefficients**: cluster bootstrap, 500 replicates. Runs (seeds) are resampled with replacement within each condition (e.g. each depth), the model is refitted, and the 5–95 (90% CI) and 2.5–97.5 (95% CI) percentiles are reported. Decision rule B-C2(i) uses the 90% CI.
- **Median k\* per condition (T1)**: seeds × instances bootstrap, 2000 replicates. In each replicate:
  - each run's grid accuracies are redrawn as Binomial(n, acc)/n and its k\* recomputed;
  - runs are resampled with replacement;
  - the median is taken.

  The 90% CI is the 5–95 percentile range of those medians. With 3 seeds this interval is coarse: it is bounded by the observed seed values.
- **Noise floor (T2)**: identical A5 L8 d128 RoPE configurations on three platforms. k\* by seed (0 / 1 / 2): M4 Pro MPS fp32 24 / 8 / 24, RTX 4090 CUDA fp32 64 / 12 / 32, RTX 4090 bf16 32 / 12 / 24. Any single-cell difference smaller than this is not interpretable.

### 4.4 Accuracy against k (F4)

Per run:

  acc(k) = c + (1 − c) / (1 + exp((log₂ k − m)/s)), with chance c = 1/|G| fixed.

It is fitted by least squares on the grid points.

- m is the log₂ k at the midpoint between chance and 1.
- s is the width of the cliff in log₂ units.
- k₉₀ = 2^(m − s·ln((0.9 − c)/0.1)) = 2^(m − 2.18·s) for c = 1/60.

R² and RMSE are reported per run. On the default grid most curves have no point inside the transition, so s is only bounded above (by about one grid spacing), and the high R² reflects the two-level shape, not a validated functional form.

### 4.5 Comparison to published fits

- **Merrill & Sabharwal 2025**: depth = 4.8·log₂ n\* − 15.8, so log₂ n\* = (L + 15.8)/4.8. That is a slope of 1/4.8 = 0.208 per layer, and an implied n\* of 31 at L8 and 99 at L16.
- **Their width fit**: n\* = 7.2·log₂ w − 41.7 at depth 6, giving n\* = 8.7, 15.9, 23.1 and 30.3 at w = 128, 256, 512 and 1024. In our units that is 0.87, 0.54 and 0.39 log₂ n\* per doubling, falling with width. This is not linear in log₂ k, so it compares with our c only locally.

---

## 5. Which runs enter what

- **Inclusion.** Every B1 / Tier M / Tier P run with a `final.json` is in `runs_master.md`, with its role (headline, control, pilot, smoke). The B-C6 runs (T3/T4/T6, a different result schema) and every eval-only output (E7 probes, B-C5 interventions, B-C6b length, loop fixed points, layer geometry) are in `evals.md`, generated by `eval/eval_summary.py`. The 7 cross-training `blend` runs (one curve per group) are in `experiments_plan.md` §0g.
- **Exclusion.** The only exclusion criterion is a missing `final.json`. `not_included.md` lists each such run with its reason:
  - 3 stopped unfinished on 30 Nov and not used (Pythia seed 1 at step8000 / step36000, Qwen3-0.6B s0 leg 6);
  - one crashed and superseded (Qwen3-1.7B at lr 3·10⁻⁵);
  - in the config audit, 123 grid cells have no `final.json` (the ones above, plus cells not launched, e.g. the original lr 3·10⁻⁴ / L48 E3 cells and most `blend` cells).
- **Summaries.** Pilots and smoke tests are excluded from T1 only. Each fit in `fits.md` states its exact data selection; the A5 depth fits include the cloud `b1_precision` fp32 replicates, and the table also shows the fit without them.
