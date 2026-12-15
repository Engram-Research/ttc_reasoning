# Single-Pass Representation Discovery and Dynamic Serial Computation in Transformer State Tracking

Circuit complexity theory predicts that bounded-depth transformers under log-precision arithmetic cannot solve NC1-complete state-tracking problems as sequence length k → ∞ unless network depth scales with log k or intermediate states are written out via Chain-of-Thought (CoT). In practice, however, gradient-based learnability diverges sharply from worst-case expressivity, and existing empirical scaling studies confound optimisation stalls, right-censoring, and co-scaled sub-layer widths with architectural capacity. Across 994 training runs and 1,100 post-hoc mechanistic, dynamical, and out-of-distribution (OOD) evaluations on five finite-group word problems (Z60 and S4 in ACC0 ⊆TC0; NC1-complete A5, S5, and PSL(2, 7)), we use censoring-aware interval regression and paired patience controls to separate trainability artefacts from structural limits.

First, quadrupling curriculum patience eliminates apparent single-pass ceilings on A5 (L = 24) and solvable S4 (L = 16), while the depth ladder shows that S4 still requires depth scaling alongside NC1-complete A5 rather than admitting a constant-depth solution like Z60, confirming a gradient-descent learnability barrier rather than an expressivity limit. Jointly controlling for width and parameter count confirms that sequential depth governs single-pass horizon k∗, though multiplicative per-layer gains slow markedly past L = 16. Across narrow residual widths, non-solvable groups undergo a representation-discovery phase transition: below an optimisation threshold of 0.5–0.8 |G| (under standard 1× patience and dff = 4d), models memorise high-dimensional, non-equivariant lookup codes that collapse past k∗ ≤ 2; above it, gradient descent collapses state space onto compact, linearly equivariant group representations, whose class-mean Gram matrices recover the exact normalised character of A5’s 3-dimensional icosahedral rotation representation (9 matrix coordinates) and PSL(2, 7)’s 6-dimensional real irreducible representation. At equal sequential depth under final-answer loss and matched 1× patience, 1–2-block Pre-LN weight-tied loops trail untied networks by 4–16×.

Second, dual-mode models evaluated at identical weights, controlled format ablations, and causal trace interventions across 131 models demonstrate that CoT supplies dynamic serial computation via autoregressive token feedback, executing a memoryless one-step transition whose accuracy compounds as pk within 0.003. Matching an L = 32 single-pass model on A5 (k∗ = 384) with an L = 4 CoT model cuts parameters by 7.9× and KV-cached forward FLOPs by 1.9× in exchange for 96× more sequential layer executions. Conversely, forcing parallel Z60 summation into plain CoT induces late-chain positional failures under shallow RoPE, and non-abelian CoT models under RoPE (θ = 104) and NoPE show zero length extrapolation to 1.5× trained length. Finally, exploratory fine-tuning of pre-trained language models (0.36–1.72B parameters) under single-token group mappings reveals adaptation inertia relative to 3M-parameter scratch transformers and architecture-matched random initialisations.


## Run artefacts and verification

`runs/` holds the logs and results behind the paper (`research_notes/strand_b_results/`). Model checkpoints (`*.pt`) are not included.

| Manifest | Contents |
|---|---|
| `research_notes/strand_b_results/manifest.sha256` | 4,015 run configs, metrics and evaluation outputs under `runs/strand_b/` |
| `research_notes/strand_b_results/manifest_addendum.sha256` | 84 `state_geometry` evaluations counted in the paper but missing from the original manifest |

The 104 training logs cited in `research_notes/strand_b_results/provenance.csv` are in `runs/logs/`, unedited.

To verify from the repository root:

```bash
shasum -a 256 -c research_notes/strand_b_results/manifest.sha256
shasum -a 256 -c research_notes/strand_b_results/manifest_addendum.sha256
```
