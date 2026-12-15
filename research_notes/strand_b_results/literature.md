# Strand B: literature check and positioning

For the papers our claims lean on, the claim was checked against the paper's text. Sections 2–3 cover prior work that is closer to our work than the proposal's background section acknowledged. Section 4 states what this changes.

## 1. Proposal references: existence and claim check

✓ means the claim as worded in the proposal matches the source. ◐ means the claim needs rewording.

| Proposal reference | Resolved to | Claim in proposal | Check |
|---|---|---|---|
| Balesni et al. | Balesni, Korbak & Evans, arXiv 2411.16353 (2024); current title *Lessons from Studying Two-Hop Latent Reasoning* (first released as "The Two-Hop Curse") | latent two-hop composition fails for separately learned facts | ✓ (cite under the current title) |
| Barrington 1989 | JCSS 38(1):150–164 | non-solvable group word problems are NC¹-complete | ✓ |
| Barrington & Thérien 1988 | JACM 35(4):941–952 | solvable monoids are in ACC⁰ | ✓ |
| Deng et al. 2024 | Deng, Choi & Shieber, arXiv 2405.14838 | stepwise internalisation of CoT | ✓. Their successes are multi-digit multiplication and GSM8K, not an NC¹-hard task. See §3. |
| Feng et al. 2023 | arXiv 2305.15408 (NeurIPS 2023) | fixed-depth transformers fail at arithmetic/DP without CoT; CoT suffices | ✓ |
| Leviathan et al. 2023 | arXiv 2512.14982 (comment on how even if not trained on it, large LLMs benefit from the repetition of CoT) | fixed-depth transformers fail at arithmetic/DP without CoT; CoT suffices | ✓ |
| Geiping et al. 2025† | arXiv 2502.05171 | recurrent-depth test-time scaling | ✓ |
| Kaplan et al. 2020 | arXiv 2001.08361 | LM loss is insensitive to aspect ratio | ✓ |
| Kim et al. 2023† | SOLAR 10.7B, arXiv 2312.15166 | depth up-scaling by layer duplication plus continued training | ✓ |
| Lanham et al. 2023 | arXiv 2307.13702 | CoT corruption tests causal use | ✓ |
| Li, Liu, Zhou & Ma 2024 | arXiv 2402.12875 (ICLR 2024) | CoT lets constant-depth transformers solve serial problems | ✓. Their experiments already include a **dense "hint" arm** (§2.3), which the proposal does not mention. |
| Liu et al. 2023 | Liu, Ash, Goel, Krishnamurthy & Zhang, arXiv 2210.10749 (ICLR 2023) | log-depth shortcuts for all automata, constant depth for solvable ones, poor OOD generalisation | ✓ |
| Liu et al. 2024† | MobileLLM, arXiv 2402.14905 | deep-and-thin preferred at sub-billion scale | ✓ |
| McLeish et al. 2025† | *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence*, arXiv 2511.07384 | looping can be retrofitted into pretrained models | ✓ (use the full title) |
| Merrill & Sabharwal | *The Expressive Power of Transformers with Chain of Thought*, arXiv 2310.07923 (ICLR 2024) | CoT length sets expressivity; fixed depth is in TC⁰ | ✓ |
| Merrill, Petty & Sabharwal | *The Illusion of State in State-Space Models*, arXiv 2404.08819 (ICML 2024) | A5 vs. Z60-type controls isolate serial composition | ✓ (their experiments use A5/S5 against abelian and solvable controls) |
| Pfau, Merrill & Bowman 2024 | arXiv 2404.15758 | filler tokens add computation without feedback | ✓. Their positive result needs dense, parallelisable supervision of the filler, which is consistent with filler not helping on A5. |
| Saunshi et al. 2025† | arXiv 2502.17416 (ICLR 2025) | looped ≈ untied on reasoning, worse on knowledge | ✓ |
| Sun et al. 2024† | *Transformer Layers as Painters*, arXiv 2407.09298 | middle layers tolerate reordering and repetition | ◐. They tolerate skipping and reordering. **Replacing middle layers by repeats of the centre layer was "the most catastrophic of all we tried"** (§3.3). Reword to "reordering and skipping". |
| Venhoff et al.† | *Base Models Know How to Reason, Thinking Models Learn When*, arXiv 2510.07364 (NeurIPS 2025 MechInterp workshop) | base models already contain reasoning mechanisms | ✓ |
| Yang et al. 2023† | Yang, Lee, Nowak & Papailiopoulos, arXiv 2311.12424 (ICLR 2024) | looped transformers learn iterative algorithms | ◐. Their setting is in-context learning of learning algorithms. Say "in-context learning algorithms". |
| Yuan et al.† | *From f(x) and g(x) to f(g(x))*, arXiv 2509.25123 (ICLR 2026) | RL can create compositional skills (contests Yue) | ✓ |
| Yue et al. | arXiv 2504.13837 | RL does not expand capability beyond the base at large pass@k | ✓ |
| Zhang et al.† | Zhang, Neubig & Yue, *On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models*, arXiv 2512.07783 (ICML 2026) | RL gains depend on pre-training headroom | ✓ |
| Akhter et al. | "Front-Loading Reasoning: The Synergy between Pretraining and Post-Training Data", arxiv 2510.03264 | why CoT is not part of pretraining for frontier LLMs | ✓ |
| Model cards; RunPod pricing | — | configurations and prices | not re-checked (read 26 Nov) |

**Verdict.** No reference is fabricated. Two need rewording (Sun et al., Yang et al.). Three need their full titles (Balesni, McLeish, Zhang). The proposal's "Gap" paragraph (§2) is **no longer true as written**: §2 below shows that depth versus log-length on A5 has been measured and fitted before.

## 2. Closest prior work: what it did and how Strand B differs

### 2.1 Merrill & Sabharwal 2025, *A Little Depth Goes a Long Way* (arXiv 2503.03961, NeurIPS 2025)

**Theory.** Depth Θ(log n) suffices for regular-language recognition (including A5) and graph connectivity. A fixed-depth transformer needs superpolynomial width to escape TC⁰.

**Experiment** (§7, App. F):
- Setup: A5; **dense labels** (the running product at every token); a length curriculum 2, 4, …, 2^i.
- Two sweeps:
  - width 512 with depth {6, 9, 12, 15, 18, 21, 24};
  - depth 6 with width {128, 256, 512, 1024}.
- n\* is the largest token index with ≥ 95% validation accuracy, taking the **best seed** per cell. They used 3–8 seeds and about 1000 GPU-h in total.

**Results (Fig. 2):**
- depth = 4.8 · log₂ n\* − 15.8, r² = 0.93, i.e. **0.21 log₂ n\* per layer**;
- n\* = 7.2 · log₂ width − 41.7, r² = 0.98;
- their depth-24 runs hit the 128 ceiling.

**Against Strand B.** This is the direct precedent for our depth law.

| | M&S 2025 | Strand B (A5, RoPE) |
|---|---|---|
| supervision | dense (every prefix) | final answer only |
| width | 512 | 128 (plus 64/256 sweeps) |
| aggregation | max over seeds, OLS on points | every seed, interval regression with censoring, cluster bootstrap |
| threshold | 95% per token index | 90%, contiguous in k |
| width effect, log₂ k per doubling | 0.87 / 0.54 / 0.39 at 128→256→512→1024 (depth 6; from their fit) | 0.257 [0.112, 0.401] RoPE, ≈ 0 NoPE (d64–256, L4/L8) |
| slope, log₂ k per layer | 0.21 (L6–24) | 0.178 [0.140, 0.229] (L2–24); 0.394 for L ≤ 8, 0.099 for L8–24 |
| implied k at L8 / L16 | ≈ 31 / 97 (from their fit) | median 24 / 64; seed max 64 / 96 |
| L24 | at ceiling 128 (8 runs) | ≥128, 24, 24 (trainability fails in 2 of 3 seeds) |

Despite supervision that is weaker by a factor of k, **our all-depth slope is inside a CI that contains theirs**, and our levels are close to their best-seed fit. Our new contributions on this axis are:
- the curvature (steep to L8, shallow beyond);
- the seed-level spread and trainability failures, which max-over-seeds hides;
- final-answer supervision;
- censoring-aware estimation.

The headline "log k\* is roughly linear in depth" is theirs and must be cited as such.

### 2.2 He, Fan, Xiao, Marculescu & Ribeiro 2026, *Ceiling of a Task* (arXiv 2609.33134, 27 Sep 2026)

**Theory.** A task's *ceiling* is the best accuracy any shallow pipeline can reach. For serial tasks, erasing the chain forces accuracy to the ceiling (Thm 3.1). On A5 the ceiling is 1/60 + vanishing terms.

**Experiments** (§6.1, App. G):
- Models: decoder-only, RoPE, **d512, 8 heads**, L ∈ {2, 4, 8}.
- Groups: A5, S5, Z60, A4×Z5; **one model per fixed n** (8–256).
- Training: batch 256 for 6k / 10k / 16k steps; evaluation on 10k inputs.
- The chainless arm uses **dense running-product labels** "following Li et al. (2024)".

**Results:**
- CoT models: 1.000 up to n = 128, falling to 1/60 when the chain is erased.
- Chainless collapse: at n = 16 for L2 and n = 64 for L4; L8 still holds 0.886 at n = 64.
- The tracked prefix t\* is "about 8 / 30 / 110" at L2 / L4 / L8. It is defined per run (App. G, after Table 3) as "the largest index t such that per-position accuracy is at least 0.9 for every position up through t". That is the same 0.9 contiguous rule as our k\*. How runs are aggregated across seeds in Fig. 3d (mostly 3 seeds) is not stated. The appendix also notes that the no-chain runs "were introduced after the main program was finalized", and that at n = 256 "the fixed training budget becomes insufficient".
- A chain of T < n steps (writing every k-th product) stays at baseline.
- Qwen3 4–32B fall to baseline when the chain is erased.

**Against Strand B.**
- He et al.'s L8 t\* ≈ 110 is **3.5× M&S's own fit at L8** (≈ 31) and ≈ 4.6× our median.
- The three setups differ in threshold (90% vs. 95% vs. 90%), seed aggregation (not stated vs. best seed vs. every seed), width (512 vs. 512 vs. 128), supervision (dense vs. dense vs. final), and training scheme (fixed n vs. curriculum vs. curriculum).
- The gap is therefore not attributable to dense supervision alone. That is why the dense arm (§4) crosses supervision with width.

**What they do not do:**
- any plateau or ceiling confirmation of the chainless numbers (their budgets are 6–16k steps);
- width, heads, positional encoding, looping or layer reuse;
- internalisation (it is discussed only theoretically, App. A);
- pretrained vs. random initialisation on the same architecture;
- parameters vs. depth;
- uncensored CoT scaling (their CoT models stop at n = 256).

Their erasure and RL results, and their open-model results, cover ground we do not. Strand B should not claim the necessity result (B-C1 in its strong form) as new.

### 2.3 Li, Liu, Zhou & Ma 2024 (already cited)

Their experiments compare three arms:
- *base*: final answer only, our direct arm;
- *hint*: the CoT tokens as per-position labels, i.e. dense supervision without generation;
- *cot*.

The task is S5 composition at several depths, with one model per n. They report that hint is always ≥ base, and that CoT beats both by a large margin at small depth. So the dense-vs-final-answer effect is known qualitatively. It has not been measured as a plateau-confirmed k\* or as a function of depth.

### 2.4 Other directly relevant recent work (to add)

| Paper | What it shows | Bearing on Strand B |
|---|---|---|
| Petty, Merrill & Sabharwal 2026, *A Fine-Grained Hierarchy and Benchmark for State Tracking* (arXiv 2611.03094) | Averaging-hard-attention transformers express **exactly the soluble** state-tracking problems. Directly trained transformers fail even in-distribution on general finite problems. | Our S4 result (soluble, yet bounded like A5) is a **learnability** gap, not an expressivity one. This supports reading the group-ladder S4 result as "training does not find the constant-depth solvable circuit". He et al. App. H report the same for A4×Z5. |
| Sesodia, Sock, Torr & Schroeder de Witt 2026, *Inside the Loop* (arXiv 2610.24135, NeurIPS 2026) | On permutation traversal, a 4-layer block looped 8× solves the task in every seed. An identically trained untied 32-layer model never does, unless trained at a lower LR or with intermediate-layer supervision. | **The opposite sign to our B-loop result** (looped L16 u1: 6/8/32 vs. untied 64/64/96). Differences: their block has 4 layers (ours 1–2 unique), the task is different, and the LR is tuned. Report as a contrast and do not generalise. |
| Yang, Veseli, Barloy, Cadilhac et al. 2026, *Algebraic Decomposition Theory for Transformer Length Generalization* (arXiv 2608.13433) | A complete characterisation of the regular languages transformers length-generalise on (via C-RASP). | Context for the "no extrapolation claims" scope note. |
| Liu et al. 2025, *The Serial Scaling Hypothesis* (arXiv 2507.12549, ICLR 2026) | A position paper: inherently serial problems need serial compute; diffusion models included. | Framing citation for the thesis sentence. |
| Yehudai, Amsel & Bruna 2025 (arXiv 2503.01544) | None of transformers, RNNs or CoT solves compositional reasoning questions unless depth, width or CoT length grows. | Theory context for the depth/CoT trade-off. |
| Xu & Sato 2025 (arXiv 2509.25239) | Formal separation: latent thought (looping) parallelises better; CoT enables approximate counting and sampling. | Context for B-loop vs. CoT. |
| Svete, Merrill, Cotterell & Sabharwal 2026 (arXiv 2605.30523) | Padded (filler) transformer expressivity is robust to modelling choices. | Context for the filler arm. |
| Huang, Wen, Singh & Chi 2025 (arXiv 2511.07378) | Gradient descent provably learns CoT on state tracking, with length generalisation set by algebraic structure. | Theory context for CoT trainability. |
| Bai, Pres & Deng 2025, *Why Can't Transformers Learn Multiplication?* (arXiv 2510.00184) | ICoT succeeds on 4×4 multiplication where final-answer training gets < 1%. The mechanism is long-range caching. | Internalisation succeeds on a TC⁰ task. Our D-int fails on NC¹-complete A5, which is consistent with a depth bound rather than with a weak method. |
| Vompa & Tammet 2026 (arXiv 2605.04330) | Implicit deductive reasoning approaches CoT in deep models, but CoT remains necessary for depth extrapolation. | The same pattern on Horn clauses. |
| Pengmei et al. 2025, *Kinetics of Reasoning* (arXiv 2510.25791) | CoT benefit depends on task complexity; grokking dynamics. | Minor. |
| Kurtulush 2026 (arXiv 2608.09942) | No-CoT accuracy falls with per-item serial depth on LLM benchmarks; CoT is roughly depth-invariant. | Single-author LLM-benchmark evidence; cite as corroborating only. |
| Zemtsov et al. 2026 (arXiv 2610.14030); You, Fu, Feng et al. 2026, *Improving Test-Time Scaling with Adaptive Looped Transformers* (arXiv 2609.35748); Shapiro 2026 (arXiv 2608.11233) | Looped-transformer design for state tracking; test-time scaling slope of loops; retrofitting recurrence (one step per loop with intermediate supervision). | Context for loops and the "adaptive loop count" open question. |
| Petty et al. 2023, *Impact of Depth on Compositional Generalization* (arXiv 2310.19956) | Deeper is better at equal parameters, with diminishing returns. | Context for the parameters-vs-depth result. |
| Li, Li & Zhou 2025, *Skip a Layer or Loop it? Test-Time Depth Adaptation of Pretrained LLMs* (arXiv 2507.07996) | Layers of a pretrained LLM can be skipped or repeated per sample (chain-of-layers, MCTS search). For > 60% of originally wrong samples a CoLa gives the correct answer. | **Closest prior work to our stitching**: repetition of existing layers can help without training. Theirs is per-sample search on math/commonsense; ours is one fixed schedule per model on A5, evaluated on fresh paired samples. Supportive, not contradictory. |
| Zhong & Andreas 2024, *Algorithmic Capabilities of Random Transformers* (arXiv 2410.04368, NeurIPS 2024) | Randomly initialised transformers with only the embeddings trained solve modular arithmetic, associative recall and other algorithmic tasks. | Not evidence on pretrained vs. random init with full training (B-C4). `01_literature_matrix.md` misattributes it to Nikankin et al. |

### 2.5 Added after external review (28 Nov 2026)

*Every entry below was checked against its arXiv or publisher page: ID, title and authors, and the abstract was read. **[F]** means the full text was read as well. **[S]** (added 29 Nov) means ID, title, authors and abstract content were checked through search results only; the full text was not read.*

| Paper | What it shows | Bearing on Strand B |
|---|---|---|
| Zhang, Hu, Peng & Xie 2026, *…Convergence Selection in Weight-Tied Looped Transformers* (arXiv 2607.20594, 22 Jul 2026) **[F]** | Z60, S4, S5 and A5 prefix products with **dense** labels and a length curriculum. A tying ladder at effective depth 12: with width fixed, untying is mildly better. **Parameter-matched**, every untied configuration fails A5 (9/9 seeds) while tied loops learn it. Extra test-time loops rescue late positions. Non-solvability is "free"; group *order* sets the cost: S5's 120 × 120 table deadlocks, and an operator-first curriculum removes the deadlock. | **Covers B-C3's missing parameter-matched control, on our task**, with the opposite sign to our fixed-width-at-equal-depth comparison. That is not a contradiction: their comparison holds parameters fixed, ours holds depth fixed. It also covers the "order, not class" reading of the group ladder. Our curriculum already starts at k = 2 (operator-first), so S5 under our protocol (E2) tests their account under final-answer supervision. Their test-time-loop gain against our null is a genuine contrast, most likely a supervision effect. |
| Kohli, Parthasarathy & Sun 2026, *Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers* (arXiv 2604.07822, COLM 2026) | Recurrent-depth transformers achieve systematic generalisation and depth extrapolation (5-hop → 10-hop) on implicit multi-hop reasoning, where vanilla transformers fail. Design: an iteration embedding τ_t before each iteration, zero-initialised attention/MLP output projections, three-stage grokking. | The design choices our B-loop lacks: no iteration embedding, default init. Our loop null is therefore "under a plain recipe", which is how B-C3 is now worded. |
| Kapl, Angelis, Maile, von Oswald & Bauer 2026, *From Growing to Looping* (arXiv 2602.16490) | Looped and depth-grown models share depth-wise signatures. Inference-time looping of the middle block of a depth-grown model improves reasoning primitives by up to 2× without loop training. | Supports post-hoc repetition (our stitching) in grown models; our models are not grown. Context for B-C3 stitching. |
| Blayney, Arroyo, Obando-Ceron et al. 2026, *A Mechanistic Analysis of Looped Reasoning Language Models* (arXiv 2604.11791, NeurIPS 2026) | Recurrent blocks learn inference stages that mirror feed-forward models and repeat them with each iteration. | Context for loop mechanism. No state-tracking test. |
| Jeddi, Ciccone & Taati 2026, *LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation* (ICLR 2026, poster) | Time and step-size conditioning plus shortcut-consistency training over variable-length loop trajectories; budget-conditioned depth. | Another conditioning recipe that our loops lack. Context only. |
| Liang, Jin, Pan et al. 2026, *Beyond the Training Horizon: Mechanisms and Limits of Length Generalization in Looped Transformers* (arXiv 2609.33144) | Under **final-answer supervision**, on finite-state composition and other tasks, two looped schemes learn distinct mechanisms. Both degrade with depth through readout/state-propagation drift, and local errors compound. | The closest looped analysis under our supervision regime. Its "errors persist and compound" matches our plain-CoT per-step compounding (`experiments_plan.md` §4), although theirs is latent. |
| Sharma & Vu 2026, *Dense Supervision Is Not Enough: The Readout Blind Spot in Looped Language Models* (arXiv 2606.24898) | Per-loop cross-entropy through RMSNorm/LayerNorm readouts leaves the hidden-state scale uncontrolled. Norms reach 10³–10⁴ without inter-loop normalisation. | A candidate mechanism for our test-time-loop collapse (2× and 4× loops → k\* 0). It motivates the eval-only norm probe (`experiments_plan.md` §3). |
| Movahedi, Milovanović, Feigin et al. 2026, *Fixed-Point Reasoners* (arXiv 2606.18206) | Pre-norm and residual scaling fix signal propagation in deep loops, and fixed-point convergence serves as halting. Covers state tracking among other tasks. | Same: loop stability is a recipe question. |
| Sun, Song, Li, Yin, Zheng & Liu 2025, *The Curse of Depth in Large Language Models* (arXiv 2502.05795) | In Pre-LN models the residual variance grows with depth, so deep blocks approach the identity (small angular distance between consecutive layers) and contribute little. Scaling each LayerNorm output by 1/√ℓ (LayerNorm Scaling) restores them. | (1) Geometry of our loop collapse: under Pre-LN a bounded update on a growing ‖h‖ turns the read-out by O(update/‖h‖), which is the turn → 0 with 7–220× norm growth in the fixed-point probe. It holds in random-count loops too (turn@T ≈ 0, norm 12–16), so it explains the freezing, not why fixed-count loops freeze on a wrong answer. (2) Probed on our checkpoints (`experiments_plan.md` §0b): seeds stuck at 1× patience do use fewer layers (a correlate), but neither Pythia's pretraining ladder nor Qwen's continuation legs show the idle-layer signature, so it isn't the B-C4 mechanism. (3) A one-line control for E3 if L32–48 stalls. **[S]** |
| He, Li, Chang, Meng, Yin & Liu 2026, *Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts* (LOOM, arXiv 2610.01153, 1 Oct 2026) | Looping amplifies the curse of depth: hidden-state variance grows with each iteration. Scaled residual updates and embedding re-injection every loop, plus per-loop routers, make a 1.7B looped MoE improve up to 9 loops. | Our loops re-inject the embedding but have no residual scaling, so B-C3 is scoped to plain additive Pre-LN recurrence. **[S]** |
| Li, Muhtar, He, Su, Yin & Liu 2026, *Scaling to Tens of Thousands of Test-Time Iterations with Loop-Native Attention Residuals* (InfiLoop, arXiv 2610.11570, 8 Oct 2026) | More loop iterations can lower accuracy as noisy updates overwrite correct intermediate states. A learned residual that chooses which past loop states to keep fixes this: a 7M model keeps improving past 20,000 effective steps on Sudoku-Extreme. | Same direction as our test-time-loop null, from a different recurrence. A recipe, not a contradiction. **[S]** |
| Wang, Huang, Kang, González-Martínez, W. Liu & S. Liu 2026, *DepthBench: Measuring How Residual Connections Enable More Computational Depth* (arXiv 2609.32534, 26 Sep 2026) | At fixed size and recipe, LM pretraining with standard Pre-LN gains little or degrades as models get deeper and narrower; hyper-connections and full attention residuals keep improving. | Contrast with `b1_aspect` (B-C2(iii)): on A5 at ~3M parameters, plain Pre-LN L64 d64 reaches ≥ 128 in 3/3 seeds and L4 d256 stops at 12, at 1× patience. Different task, scale and metric, so a discussion point, not a replication. **[S]** |
| Cai, Zhu, Dong, He et al. 2026, *T²MLR: Transformer with Temporal Middle-Layer Recurrence* (arXiv 2607.15178) | A cached middle-layer representation of the **previous token** is fused into an earlier layer of the current one: recurrence across tokens. | Not layer repetition within a pass, so not a B-C3 precedent. Closer to CoT-without-tokens. The "S5-Retrieval" result quoted by the reviewer is not in the abstract (not checked further). |
| Grazzi, Siems, Zela, Franke et al. 2024, *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues* (arXiv 2411.12537) | Linear RNNs need negative eigenvalues to track parity and group state. | Architecture context (non-transformer). |
| Sarrof, Veitsman & Hahn 2024, *The Expressive Capacity of State Space Models: A Formal Language Perspective* (arXiv 2405.17394) | SSM expressivity on formal languages, including the star-free/non-star-free divide. | Architecture context. |
| Springer, Goyal, Wen, Kumar, Yue, Malladi, Neubig & Raghunathan 2025, *Overtrained Language Models Are Harder to Fine-Tune* (arXiv 2503.19206) | "Catastrophic overtraining": longer pretraining makes models worse after fine-tuning (OLMo-1B at 3T vs. 2.3T tokens). The cause is a systematic increase in parameter sensitivity to modification. | **The closest mechanism for B-C4** (pretrained Qwen3-0.6B, ~36T tokens, below its random init). It predicts that k\* falls with pretraining tokens, which is what E4 (the Pythia checkpoint ladder) tests. |
| Dohare, Hernandez-Garcia, Lan, Rahman, Mahmood & Sutton 2024, *Loss of plasticity in deep continual learning* (Nature 632:768–774) | Networks trained by standard methods lose the ability to learn new tasks until they learn no better than shallow networks; continual backprop (random re-init of units) restores plasticity. | The general phenomenon B-C4 may be an instance of. Cite it as the framing, not as evidence. |
| Kumar, Raghunathan, Jones et al. 2022, *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution* (arXiv 2202.10054, ICLR 2022) | Full fine-tuning at a high lr distorts pretrained features. Linear-probe-then-fine-tune avoids it. | The lr confound for B-C4: our pretrained lr (3e-4, from a 15-min pilot) may overwrite features. E4 adds low-lr cells. |
| Ruoss, Delétang, Genewein et al. 2023, *Randomized Positional Encodings Boost Length Generalization* (arXiv 2305.16843) | Positional encoding choice dominates length generalisation on algorithmic tasks. | Context for the RoPE/NoPE contrasts (width effect RoPE-only; plain-CoT failures RoPE-only). |
| Kazemnejad, Padhi, Ramamurthy et al. 2023, *The Impact of Positional Encoding on Length Generalization in Transformers* (arXiv 2305.19466, NeurIPS 2023) | NoPE length-generalises as well as or better than explicit encodings in decoder-only models. | Same. Our NoPE plain CoT reaches the cap while RoPE fails (L4 s0 edge at k = 48). |

**Positional encoding across the Tier P panel** (from the Hugging Face configs, read 27 Nov):
- Qwen3-0.6B: RoPE θ = 10⁶.
- SmolLM2-360M: θ = 10⁵.
- Llama-3.2-1B: θ = 5 × 10⁵ with llama3 frequency scaling. This is from the model card; the config is gated and was not re-read.
- Pythia-410M: θ = 10⁴ on 25 % of each head's dimensions.
- Tier X: θ = 10⁴ on all dimensions.

The panel therefore differs in θ by two orders of magnitude, a confound for any cross-model ordering (B-C4 panel rows). The Pythia ladder holds θ fixed.

**Checked and not admitted:**
- "Bilychenko" (capture-recapture for agents) is a Towards Data Science blog post, not a paper. It was found for Strand A; cite it only as a blog if at all.
- The claim that Petty, Merrill & Sabharwal 2026 tested frontier models was not found in their abstract; not quoted.
- Xu & Sato is already in §2.4.

## 3. Claims that must change

1. **Novelty of the depth law.** "log k\* grows roughly linearly with depth on A5" is M&S 2025 (slope 0.21, dense supervision, best seed). Our version is a replication under final-answer supervision, with seed-level and censoring-aware estimates, plus curvature beyond L8. The proposal's gap sentence "No study has varied depth, width, head count … on the same serial task" survives only in its conjunctive form: depth, width, heads, loops, layer order and pretraining together, with plateau confirmation.
2. **Width.** M&S find that width matters at fixed depth L6 (n\* rises linearly with log width; their r² = 0.98 uses best seeds, n = 4 widths). In log₂ units that is 0.87, 0.54 and 0.39 per doubling from 128 to 1024, so the effect shrinks with width. We find c = 0.257 log₂ k\* per doubling under RoPE (CI excludes 0) and ≈ 0 under NoPE. These do not contradict each other, but the old continuation-doc sentence "width has no measurable effect" is wrong on both counts.
3. **Direct-arm level.** He et al.'s L2/L4/L8 numbers (8 / 30 / 110) are 2–5× ours (4 / 6–8 / 24). Until the dense arm runs, our direct k\* values must be stated as **final-answer-supervised** k\*. They are not "what a fixed-depth model can do". The H_A rejection (D-int ≤ 24 vs. CoT ≥ 128 at L8) survives only if dense-supervised direct k\* stays well below 0.8 · k\*(CoT).
4. **Necessity (B-C1, strong form).** Pre-empted by He et al. (Thm 3.1 plus experiments) and by Li et al. 2024. Cite and narrow it to the substitutability evidence.
5. **Loops.** Our negative B-loop result contrasts with Sesodia et al.'s positive one. State the setting difference; do not claim "loops do not substitute for depth" in general.
6. **S4.** Read it with Petty et al. 2026 and Liu et al. 2023: constant-depth soluble circuits exist but are not found by training. This is the "weakens the complexity framing" branch of the §7 decision rule, now with a citation explaining it.
7. **Stitching.** Do not cite Sun et al. as contradicting it. They *replace* middle layers by repeats of the centre layer at fixed depth; we *add* repeats of an existing block. Cite Li, Li & Zhou 2025 as the closest precedent and Sun et al. for the general fragility of the layer stack. Our own evidence is still one full-grid-step gain (one seed) plus fractional edge shifts in confirmed windows.

8. **Loops and the group ladder after 2607.20594.**
   - B-C3: the parameter-matched control we listed as missing has been run, on our task, with tied loops winning at equal parameters. Our result (untied > looped at equal depth) is consistent with their width-fixed comparison. State B-C3 as "at equal depth" and cite them for the parameter-matched case.
   - Ladder: "group order, not class, sets the cost" is theirs under dense supervision. Our contribution is the same reading under final-answer supervision plus the PSL(2,7) width effect, pending E2.
9. **Pretraining (B-C4).**
   - Frame it with Springer et al. 2025 and Dohare et al. 2024, as a plasticity/overtraining hypothesis.
   - Do not claim it until E4 separates pretraining amount (Pythia checkpoints) from the lr choice and from the architecture.
   - Qwen3-0.6B was pretrained on ~36T tokens (Qwen3 report) and SmolLM2-360M on ~4T, not 11T, which is the 1.7B model's figure.
10. **Positional encoding.** Every RoPE-only effect we report sits next to a panel whose θ varies 100-fold, so cross-model orderings must not be read as depth effects:
    - the width effect;
    - the plain-CoT failures and holes.

## 4. Dense-supervision arm (design, motivated by §2.1–2.3)

**Format `dense`.** Same input as direct, `BOS x1..xk SEP y EOS`. The model reads x1..xk causally and is trained on the running product p_t = x1⋯x_t at every input position t, plus y at SEP. These are Li et al.'s "hint" and He et al.'s "dense supervision". There is no generation, so it is one forward pass. Evaluation is unchanged (answer logit at SEP, fresh samples, k\* definition and curriculum as before), so it is directly comparable with every direct cell.

**Grid** (Tier X, A5, RoPE, fp32, 3 seeds, the same plateau protocol and cap 128):
- L ∈ {2, 4, 8, 16} × d ∈ {128 (2 heads), 512 (8 heads, He et al.'s shape)} = 8 cells × 3 seeds = 24 runs;
- plus a d512 final-answer direct arm at L ∈ {2, 4, 8} × 3 seeds = 9 runs, to separate width from supervision.

That gives 33 runs. The 2×2 at each depth (supervision × width) then decomposes the gap to He et al.

Sources (all accessed 27 Nov 2026): [He et al.](https://arxiv.org/abs/2609.33134) · [Merrill & Sabharwal 2025](https://arxiv.org/abs/2503.03961) · [Li et al. 2024](https://arxiv.org/abs/2402.12875) · [Petty et al. 2026](https://arxiv.org/abs/2611.03094) · [Sesodia et al. 2026](https://arxiv.org/abs/2610.24135) · [Yang et al. 2026](https://arxiv.org/abs/2608.13433) · [Serial Scaling Hypothesis](https://arxiv.org/abs/2507.12549) · [Yehudai et al.](https://arxiv.org/abs/2503.01544) · [Xu & Sato](https://arxiv.org/abs/2509.25239) · [Svete et al.](https://arxiv.org/abs/2605.30523) · [Huang et al.](https://arxiv.org/abs/2511.07378) · [Bai, Pres & Deng](https://arxiv.org/abs/2510.00184) · [Vompa & Tammet](https://arxiv.org/abs/2605.04330) · [Pengmei et al.](https://arxiv.org/abs/2510.25791) · [Kurtulush](https://arxiv.org/abs/2608.09942) · [Zemtsov et al.](https://arxiv.org/abs/2610.14030) · [Adaptive looped](https://arxiv.org/abs/2609.35748) · [Shapiro](https://arxiv.org/abs/2608.11233) · [McLeish et al.](https://arxiv.org/abs/2511.07384) · [Venhoff et al.](https://arxiv.org/abs/2510.07364) · [Yuan et al.](https://arxiv.org/abs/2509.25123) · [Zhang et al.](https://arxiv.org/abs/2512.07783) · [Balesni et al.](https://arxiv.org/abs/2411.16353) · [Petty et al. 2023](https://arxiv.org/abs/2310.19956) · [Li, Li & Zhou 2025](https://arxiv.org/abs/2507.07996) · [Zhong & Andreas 2024](https://arxiv.org/abs/2410.04368) · [Zhang et al. 2026](https://arxiv.org/abs/2607.20594) · [Kohli et al.](https://arxiv.org/abs/2604.07822) · [Kapl et al.](https://arxiv.org/abs/2602.16490) · [Blayney et al.](https://arxiv.org/abs/2604.11791) · [LoopFormer](https://iclr.cc/virtual/2026/poster/10009450) · [Liang et al.](https://arxiv.org/abs/2609.33144) · [Sharma & Vu](https://arxiv.org/abs/2606.24898) · [Movahedi et al.](https://arxiv.org/abs/2606.18206) · [Sun et al. 2025](https://arxiv.org/abs/2502.05795) · [LOOM](https://arxiv.org/abs/2610.01153) · [InfiLoop](https://arxiv.org/abs/2610.11570) · [DepthBench](https://arxiv.org/abs/2609.32534) · [T²MLR](https://arxiv.org/abs/2607.15178) · [Grazzi et al.](https://arxiv.org/abs/2411.12537) · [Sarrof et al.](https://arxiv.org/abs/2405.17394) · [Springer et al.](https://arxiv.org/abs/2503.19206) · [Dohare et al.](https://www.nature.com/articles/s41586-024-07711-7) · [Kumar et al.](https://arxiv.org/abs/2202.10054) · [Ruoss et al.](https://arxiv.org/abs/2305.16843) · [Kazemnejad et al.](https://arxiv.org/abs/2305.19466)
