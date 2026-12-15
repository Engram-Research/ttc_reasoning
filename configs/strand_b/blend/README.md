# Blend suite: four groups in one transformer

42 cells (~45B tokens) on one RTX 5090, 7-10 h at fp32.  38 from-scratch cells + 4 Qwen Stage-4 runs (existing Tier P path).  Three from-scratch stages:

| file | cells | question |
|---|---|---|
| `stage1.yaml` | 15 | 4-group blend at L4/L8/L16 d128 (3.2B, evals at 0.4/1.6/3.2B) + single-A5 and single-Z60 vocab-192 controls (800M each) |
| `stage2.yaml` | 14 | routing at L4/L8: icl_routed vs cot_all (6+6) + tagged/ambiguous controls |
| `stage3.yaml` | 9 | held-out S5 from blend / Z60-only / A5-only at L8 (random is already in the master table) |

Stage 0 (`stage0.yaml`) is 8 tiny CPU cells that exercise every format before
any GPU hour.

## Commands

```bash
uv run python -m ttc_reasoning.strand_b.train.grid configs/strand_b/blend/stage0.yaml
uv run python -m ttc_reasoning.strand_b.eval.blend_report
# pod (after scripts/remote/setup.sh):
STAGES="0 1 2 3" WORKERS=4 bash scripts/remote/blend_5090.sh
```

## Decisions that keep this compatible with Strand B

* **PSL(2,7) keeps the legacy labelling.** `Group.identity` is 76, not 0; the
  blend sampler starts `s_0` at `group.identity`.  No existing PSL27 run is
  silently permuted, and old/new PSL27 token ids mean the same element.  A
  test asserts this.
* **One shared 192-token vocabulary** (elements 0-167, controls 168-175, tags
  176-182).  `word_problem.Vocab(order+5)` remains untouched for the old cells;
  blend cells use `tasks/blend.py`.  A 192-wide head is not logit-comparable to
  an `order+5` cell, but accuracy at k is.
* **Two horizons, two names.** `k_star` is `eval/kstar.k_star` (integer
  contiguous envelope) on the **greedy end-to-end** curve, which is the primary
  horizon.  `k_star_tf` is the same estimator on the teacher-forced curve and is
  a diagnostic only (`step_p` locates a broken step).  `k90` is the
  log2-interpolated crossing from `results_table.k90`, stored separately.
  `runs_master.md`'s `k90` therefore keeps its existing meaning.
* **`blend` is its own family** under `runs/strand_b/blend/`.  `results_table`
  skips it explicitly; `eval/blend_report.py` expands one cell into per-group
  rows.  No existing table is rewritten.
* The trainer uses the repo's `runtime` (bf16, fused AdamW, atomic
  checkpoints), `grid.py` locks/queue/provenance, and `save_model`.  It writes
  the repo's `config.json` / `metrics.jsonl` / `model.pt` / `final.json`
  contract; `final.json` also carries `groups` for the report.
* **Optimiser, batch and curriculum interval follow Strand B.** AdamW betas (0.9, 0.98); `tokens` counts batch
  positions including padding, as in `train/trainer.py` (`tokens_real` leaves padding out); greedy curriculum check
  on `eval_n` words every 16.384M tokens (1000 steps); a group is complete when it *passes* at the cap.
  Still different: no plateau stop, lr drops or lr reset (constant lr to the token budget).
* **Group weights are token shares.** Each step builds one sub-batch per group (weight x 16,384 positions at that
  group's k) and minimises the weighted sum of the sub-batch mean losses. `group_tokens` is logged.
* **Ambiguous control.** `bayes_ceiling` is the Bayes-optimal argmax accuracy on the scored words (equal priors). Only
  the mean over groups (`ambiguous` in `final.json`, about 0.75 at large k) bounds a model. Z60 vs A5 is the only
  ambiguous pair; token ids reveal S4 and PSL27. Judge routing on Z60 and A5 for the same reason.
* **Interrupting a cell** saves `ckpt.pt` and writes no `final.json`; re-running the config resumes it.
* **Parity gate (M1):** `bash scripts/m1/run.sh configs/strand_b/m1/blend_parity.yaml`.
* The three scientific choices: equal group weights in stage 1 (so `blend`
  matches each single-group cell's own 800M tokens), a token budget rather
  than a step budget, and per-group curricula.
