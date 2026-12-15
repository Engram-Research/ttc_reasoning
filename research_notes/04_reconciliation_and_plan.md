# Reconciliation: your literature.md vs this audit

*27 Nov 2026. This supersedes four rows in `00_claims_and_internal_audit.md` and two in `01_literature_matrix.md`. Where we disagree, the reason is stated.*

---

## 1. What your check adds that my sweep missed

| Finding | Why it matters | Effect on Strand B |
|---|---|---|
| **Merrill & Sabharwal 2025 (2503.03961) already fit the depth law on A5**: depth = 4.8·log₂ n\* − 15.8, r²=0.93 → **0.21 log₂ n\* per layer**, dense labels, best seed, depth 6–24. | This is not "adjacent theory"; it is the same task, same group, a fitted law. | **B-C2's law is COVERED, not PARTIAL.** The repo's all-depth slope 0.178 [0.140,0.229] sits inside a CI containing 0.21. What remains is curvature (0.394 for L≤8, 0.099 for L8–24), seed-level spread, final-answer supervision, and censoring-aware estimation. |
| **M&S also measured width at fixed depth**: n\* = 7.2·log₂ width − 41.7, r²=0.98 at depth 6, widths 128–1024. | The proposal's gap sentence "no study has varied width at fixed depth" is false. | **Width invariance is dead on both sides**: literature says width matters; the repo's RoPE coefficient (c=+0.257) says width matters. See §2.1. |
| **Sun et al. 2024 (2407.09298) did test layer repetition**: replacing middle layers with repeats of the centre layer was "the most catastrophic of all we tried" (§3.3). | My matrix said repetition was not covered. It is — and the result is the opposite of the repo's stitching exception. | **Stitching exception is CONTRADICTED by closer prior work.** Demote from "possibly new" to "must be replicated or dropped". |
| **Sesodia et al. 2026, *Inside the Loop* (2610.24135)**: a 4-layer block looped 8× solves permutation traversal in every seed; an identically trained untied 32-layer model never does (unless lower LR or intermediate supervision). | Directly **opposite sign** to B-loop (looped 6/8/32 vs untied 64/64/96). | **B-C3 cannot be stated as "loops do not substitute for depth".** It is a setting-dependent contrast. The repo's 1–2 unique-layer block and untuned LR are the likely explanation. |
| **Petty, Merrill & Sabharwal 2026 (2611.03094)**: averaging-hard-attention transformers express exactly the solvable state-tracking problems; directly trained transformers fail even in-distribution on general finite problems. | Explains the S4 anomaly without abandoning the theory. | **S4 bounded ⇒ learnability, not expressivity.** This is the citation the group-ladder discussion needs. Reframe the intercept as learnability. |
| **Bai, Pres & Deng 2025 (2510.00184)**: ICoT succeeds on 4×4 multiplication where final-answer training is <1%; mechanism is long-range caching. | Separates "internalisation works on TC0" from "internalisation fails on NC1". | **D-int collapse on A5 is a depth boundary, not a weak method** — but only if the dense/direct control confirms it. |
| **Kurtulush 2026 (2608.09942)** is single-author LLM-benchmark evidence. | I had it as HIGH threat. | Downgrade to corroborating. Still cite. |

---

## 2. Three corrections to my audit

### 2.1 Width: I was wrong to call F2 an artifact
I argued the RoPE width coefficient was driven by pooling censored aspect-ratio cells. The raw L4/L8 cells alone give c≈0.24 (my own recomputation), and **M&S's independent width sweep gives ≈0.3 log₂ n\* per doubling**. The effect is real under RoPE and absent under NoPE. The correct statement is:

> Width raises k\* under RoPE (≈0.25 log₂ k\* per doubling, consistent with M&S 2025's 0.3), and does not under NoPE. Depth adds ≈0.18–0.21 log₂ k\* per layer. Width is a weaker axis than depth, not a null one.

This also means the repo's B-C2(ii) decision rule **fails**, and the head result (2 heads is the outlier; 4/8 heads tie) is probably a RoPE capacity effect rather than a general "head count" law.

### 2.2 The depth law is a replication, not a narrow increment
My matrix called it PARTIAL on the grounds that prior work had only a qualitative relation. M&S have the fit. Update to **COVERED**, with the four deltas above as the only contribution. Do not write "we discover a depth law".

### 2.3 Stitching and loops: from "open" to "contradicted / setting-dependent"
- Sun et al. explicitly found centre-layer repetition catastrophic. The repo's L16 layer-12 gain is either an anomaly of a different regime (trained-from-scratch, A5, RoPE, one seed) or a threshold artifact. It cannot be presented as a new general phenomenon.
- Sesodia et al. found looped > untied on permutation traversal. The repo found the reverse. The difference is block size (4 layers vs 1–2), LR, and task. This is a **contrast paper**, not a negative result about loops.

---

## 3. Two corrections to your literature.md

### 3.1 t\* does have a stated threshold
Your §2.2 says "No accuracy threshold is stated for t\*". The paper's experimental setup (arXiv:2609.33134, §6.1) defines it: *"the tracked prefix t\* is defined as the largest index t such that per-position accuracy is at least 0.9 for every position up through t."* That is the same 0.9 rule as k\*. Correct the doc before circulating it.

### 3.2 The 2–5× level gap is partly aggregation, not only supervision
The paper reports t\* ≈ 8 / 30 / 110 at L2 / L4 / L8, but also "L=8 still holds 0.886 at n=64". Those coexist only if t\* is a **max over seeds** (or a different eval) while 0.886 is a mean. M&S's n\* is also best-seed; the repo's k\* is a per-run value summarised by median across seeds. So:

- repo median at L8 = 24; M&S best-seed fit ≈ 31 → close;
- He et al. best-seed t\* ≈ 110 → 3.5× the M&S fit, not 4.6× the repo median.

The dense arm must report **both median and max across seeds**, or the comparison to He et al. will overstate the gap and the 2×2 will be read as confirming a difference that is partly aggregation. This is the single most important design fix in your §4.

---

## 4. Updated claim status (replaces the earlier table)

| Claim | Status now | Basis |
|---|---|---|
| B-C1 necessity / substitutability | **COVERED** | 2609.33134 (theory + A5 experiments); 2402.12875 (S5) |
| B-C2 depth law | **COVERED** (fit on A5, slope 0.21) | 2503.03961 |
| B-C2 width invariance | **FALSE** (matters under RoPE; null under NoPE) | 2503.03961 + repo F2 + raw cells |
| B-C2 heads | **OPEN but weak** (RoPE-only, n=3) | no prior work found |
| Group ladder S4/A5/PSL | **OPEN anomaly** (S4 harder than A5; PSL slope steeper) | no prior ladder; 2611.03094 explains S4 as learnability |
| B-C3 loops ≡ depth | **CONTRADICTED in one direction, supported in another** | Saunshi (looped≈untied, iterative) vs repo (looped≪untied, A5) vs Sesodia (looped>untied, permutation traversal) |
| B-C3 stitching | **CONTRADICTED** (centre-layer repetition catastrophic in Sun et al.) | 2407.09298 §3.3 |
| B-C4 pretraining | **CONTRADICTED by repo data; literature says pretraining matters** | repo p_rand 64/≥128 vs p 16/32; 2512.07783; 2410.04368 |
| B-C4 panel ordering | **FALSIFIED by repo data** | Llama 24 > Qwen 16 = Qwen1.7 16 > SmolLM 12 |
| B-C5 mechanism | **COVERED** | 2609.33134 erasure/locality |
| B-C6 / T6 class transfer | **OPEN** | no prior work found |
| D-int | **PARTIAL** (Deng recovers 73–75% of CoT on GSM8K; fails at 11×11; ICoT works on TC0 multiplication) | 2405.14838; 2510.00184 |
| Filler | **COVERED for A5; general "never" false** | 2609.33134; 2505.21024; 2607.03502 |

---

## 5. Revised sequence (your dense arm is the right first move)

Your §4 dense arm is a better immediate spend than my T6 recommendation, because it is **defensive**: it fixes the comparison to M&S and He et al. before any novelty claim. T6 remains the **offensive** bet.

**Order:**

1. **Dense arm (your 33 runs)** — but with two changes:
   - report median and max across seeds, and use the same 0.9 contiguous rule for both arms;
   - add a d512 **NoPE** cell (2 depths) if cheap, because every contested effect in the repo is RoPE-specific. Without it, the 2×2 confounds supervision with positional encoding at d512.
2. **T6 class transfer** — the only open claim. Run it on Tier X in parallel; it does not depend on the dense arm.
3. **Loop control** — replicate Sesodia's 4-layer-block/looped-8× setup on A5 before saying anything about loops. Add the parameter-matched untied control. This is now a *replication with a contrast*, not a discovery.
4. **Pretrained control** — matched tokens, LR sweep, warmup, frozen embeddings. If random init still wins, that is the paper's best negative result.
5. **Drop stitching** unless s1/s2 and L10/L12 replicate it. Sun et al. already found the general operation catastrophic; a single-seed exception will not survive review.

**Do not** run more Tier P cells, B4, or fixed-multiplier test-time loops before 1–3.

---

## 6. What the paper is now

Not: "we show that depth bounds single-pass serial reasoning."

But: **"Where the depth law comes from, and where it breaks."** Three empirical contributions, all defensible with the data already in hand plus the dense arm and T6:

1. **Supervision changes the level, not the slope.** Final-answer k\* is lower than dense-supervised k\* at the same depth; the log-linear depth relation survives. (Needs the dense arm; reconciles M&S vs He et al. vs repo.)
2. **Width is a second, weaker axis, and only under RoPE.** (Needs the width replication; contradicts the old invariance claim but is consistent with M&S.)
3. **The group and the loop break the law in informative ways.** S4 is bounded by learnability, not expressivity (Petty et al.); loops can beat untied depth on permutation traversal (Sesodia) but not with a 1-layer block on A5. T6 then tests whether the *step* transfers across complexity class.

That is a real paper, and none of its three claims is in 2609.33134 or 2503.03961.
