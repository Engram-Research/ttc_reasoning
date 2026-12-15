"""Master results table for Strand B: every run directory and every stitching file under runs/strand_b.

Nothing is filtered. Each training cell gets a `role` (headline, control, pilot, smoke, ...) so readers can
see what a row was for, and a `status` derived from its stop reason and cap:
  estimate:     stopped on plateau or completed below the cap
  censored:     k* equals the evaluation cap (true k* >= cap)
  lower_bound:  stopped on a token, time or step budget below the cap (true k* >= reported)
Directories without final.json are listed in not_included.md with the reason (running or crashed).

k*_lo / k*_hi recompute k* with the Wilson 95% lower / upper bound of each grid point's accuracy in place
of the point estimate (n = eval_n samples per k), i.e. the k* range consistent with evaluation noise.
k90 interpolates the 0.9 crossing linearly in log2 k between the last grid point >= 0.9 and the next one.

  python -m ttc_reasoning.strand_b.eval.results_table --out research_notes/strand_b_results
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import yaml

from ttc_reasoning.common.paths import CONFIGS_DIR, RUNS_DIR
from ttc_reasoning.strand_b.eval.kstar import k_star
from ttc_reasoning.strand_b.eval.provenance import G4090, G5090, M1, M4, PRO, provenance
from ttc_reasoning.strand_b.eval.provenance import write as write_provenance

ROLES = {
  "b1_main": "headline: Stage 1 (A5/Z60 x D/F/CoT/CoT-echo x L x pos)",
  "b1_dint": "headline: D-int from Stage 1 CoT parents",
  "b1_size": "headline: depth x width (seed 0 grid + L12/L16 replicates)",
  "b1_depth": "headline: depth L20/L24",
  "b1_aspect": "headline: aspect ratio at ~3M params",
  "b1_heads": "headline: head count at fixed attention params",
  "b1_loop": "headline: weight-shared loops",
  "b1_groups": "headline: group ladder (S4, PSL(2,7))",
  "b1_groups_dint": "headline: group ladder D-int",
  "b1_cot_uncensored": "headline: CoT with cap 512",
  "b1_precision": "control: fp32 vs bf16 at L8 d128",
  "m_shapes": "headline: Tier M shapes",
  "m_dint": "headline: Tier M D-int",
  "p_main": "headline: Tier P panel",
  "p_rand": "headline: Tier P random-init control",
  "p_dint": "headline: Tier P D-int",
  "p_cont": "headline: Tier P continuation leg 1",
  "p_cont2": "headline: Tier P continuation leg 2",
  "p_cont3": "headline: Tier P continuation leg 3",
  "p_cont4": "headline: Tier P continuation leg 4",
  "p_cont5": "headline: Tier P continuation leg 5",
  "p_pythia": "headline: E4 Pythia-410M pretraining-checkpoint ladder x lr",
  "p_lowlr": "control: E4 Qwen3-0.6B pretrained at low lr",
  "b1_shapes": "headline: E1 heads vs. attention width",
  "b1_opsize": "headline: E2 operator size (d64 head/MLP variants) and S5",
  "b1_patience4": "control: E5 4x patience",
  "b1_depth_form": "headline: E3 depth law at 4x patience, cap 512",
  "b1_cap512_s4": "headline: E5 follow-up, S4 at 4x patience, cap 512",
  "b1_shapes_p4": "headline: E1 heads at 4x patience",
  "b1_dint_controls": "control: E6 D-int linear schedule and Z60",
  "b1_dense": "headline: dense per-position supervision",
  "b1_groups_a5": "headline: group ladder, same-platform A5 reference",
  "b1_cot_scaling": "headline: CoT / CoT-echo to k 2048",
  "b1_cot_scaling_cont": "headline: CoT scaling continuation legs",
  "b1_cot_scaling_nope": "headline: CoT to k 2048 under NoPE",
  "b2_seeds_p1": "headline: review round, seeds 3-6 at 1x patience (A5 L8 on M1 Pro, S4 L8 on M4 Pro)",
  "b2_seeds_p4": "headline: review round, seeds 3-6 at 4x patience, paired with b2_seeds_p1 on the same machine",
  "b2_dense_p4": "headline: review round, dense labels at 4x patience (A5 L8, seeds 3-5, M1 Pro)",
  "b2_d64_heads": "headline: review round, d64 with 4x16 / 8x8 heads at 4x patience (PSL(2,7), S4)",
  "b3_formats": "control: format controls (fill_states, copy) with same-machine direct / CoT / CoT-echo baselines, L8 and L4",
  "b3_formats_p4": "control: format controls and direct at 4x patience (A5 L8)",
  "b3_both": "control: one model with a direct and a trace mode, half the tokens each (one row per mode)",
  "b3_both_p4": "control: b3_both at 4x patience (A5 L8; one row per mode)",
  "b3_direct8k": "control: direct only, 8192 tokens per step, 4x patience (matches the direct half of b3_both)",
  "b3_dsweep": "headline: round 3 width sweep at L8, 1x patience (A5 / S5 / PSL(2,7) d32-128 on M4 and M1; S4 d16-64 "
  "incl. ff64 on M4)",
  "b3_d64_heads": "headline: round 3, d64 head splits (2x32 / 4x16 / 8x8) at 4x patience, A5 and S5 (M1 Pro and an RTX 4090 pod; "
  "per-run machine path in hw)",
  "b3_opsize_s5": "headline: round 3, S5 L8 d64 operator-size arms (1x64 heads, 16x MLP), 1x patience (M1 Pro)",
  "b3_loop": "headline: round 3 loop variants, A5 L16 u1 with loop-index embedding and/or residual scale 0.25 (M4 Pro)",
  "b3_formats_m4": "control: round 3, copy at L4 RoPE with same-machine direct baseline (M4 Pro)",
  "p_lr_pilot": "pilot: Tier P learning-rate search (time-capped by design)",
  "b1_pilot": "pilot: protocol v1 (k cap 32)",
  "b1_pilot_v2": "pilot: protocol v2 (k cap 64)",
  "b1_pilot_v3": "pilot: protocol v3 (k cap 64)",
  "b1_pilot_echo": "pilot: CoT-echo format (k cap 64)",
  "smoke_small_locks": "smoke: queue locking test (k cap 8)",
  "smoke_small_resume": "smoke: checkpoint resume test",
}

# Tier P shapes (Hugging Face config.json, read 26 Nov 2026): layers, d_model, query heads
PANEL = {
  "SmolLM2-360M": (32, 960, 15),
  "Qwen3-0.6B-Base": (28, 1024, 16),
  "Qwen3-1.7B-Base": (28, 2048, 16),
  "Llama-3.2-1B": (16, 2048, 32),
  "pythia-410m": (24, 1024, 16),
}

# Why a cell has no final.json, from the config comments; shown next to the automatic reason
NOTES = {
  "p_main/A5_direct_Qwen3-1.7B-Base_pretrained_k128_s0_bf16": "lr 3e-5 (from a near-tied pilot) stalled at k* 3, then "
  "crashed on a full volume; superseded by the lr 1e-4 rerun `..._lr0.0001` (configs/strand_b/remote/p_main_b2.yaml)",
  "p_cont5/A5_direct_Qwen3-0.6B-Base_pretrained_k128_s0_bf16": "leg 6 of Qwen s0, stopped unfinished on 30 Nov; not used",
  "p_pythia/A5_direct_pythia-410m@step8000_pretrained_k128_s1_bf16_lr0.0001": "Pythia seed 1, stopped unfinished on 30 Nov; "
  "not used",
  "p_pythia/A5_direct_pythia-410m@step36000_pretrained_k128_s1_bf16_lr0.0001": "Pythia seed 1, stopped unfinished on 30 Nov "
  "before its first evaluation; not used",
}

# Families whose cells are defined but not finished on purpose (queued or running elsewhere); everything
# else without a run directory is reported as missing
PENDING = {
  "bc6a_strategy": "B-C6a; B-C6 runs are summarised outside the master table (evals.md)",
  "bc6a_t4_patience4": "B-C6a T4 at 4x patience; B-C6 runs are summarised outside the master table (evals.md)",
  "bc6_pilot": "B-C6 pilot; B-C6 runs are summarised outside the master table",
  "b1_patience4": "not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead",
  "b1_shapes": "not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first)",
  "b1_depth_form": "not launched: E3 ran as re-planned 28 Nov (lr 1e-3, L8-32, complete 30 Nov); the lr 3e-4 / L48 cells of remote/b1_depth_form.yaml share run names with it",
  "p_pythia": "seed 1 at step8000 / step36000 stopped unfinished on 30 Nov (no final.json; not used)",
  "p_cont5": "s0 leg 6 stopped unfinished on 30 Nov (no final.json; not used)",
}

# Families trained by train/extrap_trainer.py (B-C6 tasks T3/T4/T6): different final.json schema
# (k* per novelty split), summarised in bc6_results.md instead of the master table
EXTRAP_FAMILIES = {"bc6_pilot", "bc6a_strategy", "bc6a_t4_patience4", "bc6c_t6", "b3_t6_short"}
# One cell -> several group curves; summarised by eval/blend_report.py, not the master table
BLEND_FAMILIES = {"blend"}

STITCH_N = {"b1_stitch": 512, "p_stitch": 256, "p_stitch_w1": 256, "p_stitch_ctrl": 256, "p_stitch_confirm": 1024}


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
  if n <= 0:
    return 0.0, 1.0
  den = 1 + z * z / n
  centre = (p + z * z / (2 * n)) / den
  half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
  return max(0.0, centre - half), min(1.0, centre + half)


def k90(curve: dict[int, float], threshold: float = 0.9) -> float:
  """0.9 crossing, interpolated in log2 k; the cap itself if never crossed below it, 0 if acc(1) < 0.9."""
  ks = sorted(curve)
  prev = None
  for k in ks:
    if curve[k] < threshold:
      if prev is None:
        return 0.0
      a0, a1 = curve[prev], curve[k]
      t = (a0 - threshold) / (a0 - a1)
      return 2 ** (math.log2(prev) + t * (math.log2(k) - math.log2(prev)))
    prev = k
  return float(ks[-1])


def model_name(cfg: dict) -> str:
  return cfg.get("pretrained", "").split("/")[-1]


def arm(cfg: dict, final: dict) -> str:
  if "parent" in final:
    return f"dint({final['parent']})"
  return cfg.get("fmt", "direct")


def shape(cfg: dict) -> tuple[int, int, int, int]:
  m = model_name(cfg)
  if m:
    L, d, h = PANEL[m]
    return L, d, h, d // h
  h = cfg.get("n_heads", 0)
  hd = cfg.get("head_dim") or (cfg.get("d_model", 0) // h if h else 0)
  return cfg.get("n_layers", 0), cfg.get("d_model", 0), h, hd


def precision(run_dir: Path, cfg: dict) -> str:
  return "bf16" if cfg.get("amp") == "bf16" or run_dir.name.endswith("_bf16") else "fp32"


def status(final: dict, cap: int) -> str:
  if final["k_star"] >= cap:
    return "censored"
  if final.get("stop_reason") in ("tokens", "time", "budget"):
    return "lower_bound"
  return "estimate"


def lineage(run_dir: Path, cfg: dict) -> tuple[str, float]:
  """(chain of init_from parents, cumulative training tokens including all parents)."""
  chain, tokens, cur = [], 0.0, (run_dir, cfg)
  seen = set()
  while cur is not None and cur[0] not in seen:
    seen.add(cur[0])
    f = cur[0] / "final.json"
    if f.exists():
      tokens += json.loads(f.read_text()).get("tokens") or 0
    parent = cur[1].get("init_from", "")
    if not parent:
      break
    pdir = (RUNS_DIR / parent).parent
    chain.append(f"{pdir.parent.name}/{pdir.name}")
    pcfg = pdir / "config.json"
    cur = (pdir, json.loads(pcfg.read_text())) if pcfg.exists() else None
  return " <- ".join(chain), tokens


def training_rows(root: Path) -> tuple[list[dict], list[dict]]:
  rows, missing = [], []
  for run_dir in sorted(p for p in root.glob("*/*") if p.is_dir()):
    family = run_dir.parent.name
    if family in EXTRAP_FAMILIES or family in BLEND_FAMILIES:
      continue
    cfg_f, fin_f = run_dir / "config.json", run_dir / "final.json"
    if not fin_f.exists():
      failed = (run_dir / "failed.json").exists()
      last = {}
      log = run_dir / "metrics.jsonl"
      if log.exists() and log.stat().st_size:
        last = json.loads(log.read_text().strip().splitlines()[-1])
      missing.append({
        "family": family,
        "name": run_dir.name,
        "reason": "crashed (failed.json)" if failed else "no final.json (running or stopped unfinished)",
        "last_step": last.get("step"),
        "last_k_cur": last.get("k_cur"),
        "last_k_star": last.get("k_star"),
      })
      continue
    cfg = json.loads(cfg_f.read_text())
    final = json.loads(fin_f.read_text())
    if "modes" in final:  # train/both.py: one row per mode, same weights
      views = [(f"both:{m}", {**final, **v}) for m, v in final["modes"].items()]
    else:
      views = [(arm(cfg, final), final)]
    for arm_name, view in views:
      rows.append(training_row(run_dir, cfg, view, arm_name))
  return rows, missing


def training_row(run_dir: Path, cfg: dict, final: dict, arm_name: str) -> dict:
  curve = {int(k): v for k, v in final["acc"].items()}
  cap = max(curve)
  n = cfg.get("eval_n", 512)
  lo = k_star({k: wilson(a, n)[0] for k, a in curve.items()})
  hi = k_star({k: wilson(a, n)[1] for k, a in curve.items()})
  L, d, h, hd = shape(cfg)
  chain, cum_tokens = lineage(run_dir, cfg)
  loops = cfg.get("n_unique", 0)
  family = run_dir.parent.name
  return {
    "family": family,
    "role": ROLES.get(family, "unassigned"),
    "name": run_dir.name,
    "group": cfg.get("group", ""),
    "arm": arm_name,
    "model": model_name(cfg) or "scratch",
    "init": (cfg.get("init", "pretrained") + (f"@{cfg['revision']}" if cfg.get("revision") else ""))
    if model_name(cfg)
    else "scratch",
    "L": L,
    "d": d,
    "heads": h,
    "head_dim": hd,
    "d_ff_mult": cfg.get("d_ff_mult", 4) if not model_name(cfg) else "",
    "n_unique": loops,
    "loop_sample": cfg.get("loop_sample", False),
    "pos": "rope" if model_name(cfg) else cfg.get("pos", ""),
    "params": final.get("params", cfg.get("params")),
    "seed": cfg.get("seed"),
    "precision": precision(run_dir, cfg),
    "lr": final.get("lr", cfg.get("lr")),
    "cap": cap,
    "eval_n": n,
    "k_star": final["k_star"],
    "k_star_lo": lo,
    "k_star_hi": hi,
    "k90": round(k90(curve), 2),
    "status": status(final, cap),
    "stop_reason": final.get("stop_reason", "n/a (eval only)"),
    "k_cur_final": final.get("k_cur_final"),
    "steps": final.get("steps_run"),
    "tokens": final.get("tokens"),
    "cum_tokens": cum_tokens or None,
    "train_h": round(final.get("train_s", 0) / 3600, 2),
    "step_p": final.get("step_p"),
    "init_chain": chain,
    "loops_k_star": json.dumps({r: v["k_star"] for r, v in final.get("loops", {}).items()}) if loops else "",
    "curve": json.dumps(curve),
  }


def stitch_rows(root: Path) -> list[dict]:
  rows = []
  for f in sorted(root.glob("*stitch*/*.json")):
    family = f.parent.name
    data = json.loads(f.read_text())
    for r in data:
      curve = r.get("curve") or r.get("acc")
      rows.append({
        "family": family,
        "model": f.stem,
        "x": r["x"],
        "y": r["y"],
        "r": r["r"],
        "depth": r.get("depth", ""),
        "k_star": r.get("k_star", ""),
        "n": STITCH_N.get(family, ""),
        "screen_acc_24": r.get("screen_acc_24", ""),
        "curve": json.dumps({int(k): v for k, v in curve.items()}),
      })
  return rows


def stitch_summary(rows: list[dict]) -> list[dict]:
  out = []
  for key in sorted({(r["family"], r["model"]) for r in rows}):
    rs = [r for r in rows if (r["family"], r["model"]) == key]
    base = next(r for r in rs if r["x"] is None)
    st = [r for r in rs if r["x"] is not None]
    if base["k_star"] == "":  # confirm files: accuracy at fine k, no k*
      out.append({
        "family": key[0],
        "model": key[1],
        "baseline": base["curve"],
        "n_schedules": len(st),
        "best": "; ".join(f"L{r['x']}-{r['y']} x{r['r']}: {r['curve']}" for r in st),
      })
      continue
    ks = sorted(r["k_star"] for r in st)
    best = max(st, key=lambda r: r["k_star"]) if st else None
    out.append({
      "family": key[0],
      "model": key[1],
      "baseline": base["k_star"],
      "n_schedules": len(st),
      "best": f"{best['k_star']} (L{best['x']}-{best['y']} x{best['r']})" if best else "",
      "median": f"{median(ks):g}" if ks else "",
      "n_ge_baseline": sum(k >= base["k_star"] for k in ks),
      "n_gt_baseline": sum(k > base["k_star"] for k in ks),
    })
  return out


def config_audit(root: Path) -> list[dict]:
  """Every cell defined by every grid YAML under configs/strand_b, checked for a final.json on disk."""
  from ttc_reasoning.strand_b.train.grid import cells

  out = []
  for f in sorted((CONFIGS_DIR / "strand_b").rglob("*.yaml")):
    if f.stem.endswith("_template"):  # placeholders (e.g. lr: LR36) filled in by the queue
      continue
    spec = yaml.safe_load(f.read_text())
    exp = spec.get("experiment", "b1")
    names = [c.name() for c in cells(spec)]
    missing = [n for n in names if not (root / exp / n / "final.json").exists()]
    out.append({
      "config": str(f.relative_to(CONFIGS_DIR.parent)),
      "experiment": exp,
      "cells": len(names),
      "missing": missing,
    })
  return out


def write_csv(path: Path, rows: list[dict]) -> None:
  if not rows:
    return
  with path.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def fmt_k(r: dict) -> str:
  k = r["k_star"]
  s = {"censored": f"≥{k}", "lower_bound": f"≥{k}"}.get(r["status"], str(k))
  return s if r["k_star_lo"] == r["k_star_hi"] else f"{s} [{r['k_star_lo']}–{r['k_star_hi']}]"


def md_table(headers: list[str], rows: list[list]) -> str:
  lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
  lines += ["| " + " | ".join("" if c is None else str(c) for c in row) + " |" for row in rows]
  return "\n".join(lines)


def write_markdown(
  out: Path, rows: list[dict], missing: list[dict], stitch: list[dict], audit: list[dict], manifest_hash: str
) -> None:
  head = [
    "name",
    "group",
    "arm",
    "model/init",
    "L",
    "d",
    "h×hd",
    "pos",
    "loops",
    "params",
    "seed",
    "hw",
    "prec",
    "k*",
    "k90",
    "status",
    "stop",
    "tokens (cum.)",
    "step_p",
  ]
  parts = [
    "# Strand B: master results table (all runs)\n",
    f"Generated by `python -m ttc_reasoning.strand_b.eval.results_table`; result-file manifest hash `{manifest_hash[:16]}` "
    "(`manifest.sha256`). Every run directory under `runs/strand_b` with a `final.json` is listed; directories without "
    "one are in `not_included.md`. Machine-readable: `runs_master.csv` (with full accuracy curves), `stitch_all.csv`.\n",
    "**Columns.** k\\*: largest grid k with accuracy ≥ 0.9 at every grid k' ≤ k; `≥` marks censored (k\\* = cap) or "
    "budget-stopped (lower bound) cells; the bracket is the k\\* range under Wilson 95% bounds per grid point (omitted "
    "when identical). k90: the 0.9 crossing interpolated in log₂ k. status: estimate / censored / lower_bound. "
    "hw: where it trained (M4 / M1 = local MacBook Pro M4 Pro / M1 Pro on MPS; PRO6000 / 4090 / 5090 = RunPod RTX PRO "
    "6000 Blackwell / RTX 4090 / RTX 5090 on CUDA; `a→b` = moved mid-run, `*` = placed without a log line); evidence, "
    "torch version and step ranges per run in `provenance.md` / `provenance.csv`. "
    "tokens (cum.): training tokens of this run, and in parentheses including all `init_from` parents. "
    "step_p: teacher-forced per-step accuracy of the state tokens (CoT arms). `both:*` rows: one run, two rows, the same "
    "weights scored in each mode; k_cur_final in the CSV holds both modes.\n",
  ]
  for family in sorted({r["family"] for r in rows}, key=lambda f: (ROLES.get(f, "z").split(":")[0] != "headline", f)):
    rs = [r for r in rows if r["family"] == family]
    parts.append(f"\n## `{family}`: {ROLES.get(family, 'unassigned')} ({len({r['name'] for r in rs})} runs)\n")
    body = []
    for r in rs:
      mi = r["model"] if r["model"] == "scratch" else f"{r['model']} ({r['init']})"
      loops = f"{r['n_unique']}u{'+rs' if r['loop_sample'] else ''} {r['loops_k_star']}" if r["n_unique"] else ""
      tok = ""
      if r["tokens"]:
        tok = f"{r['tokens'] / 1e6:.0f}M"
        if r["cum_tokens"] and r["cum_tokens"] != r["tokens"]:
          tok += f" ({r['cum_tokens'] / 1e6:.0f}M)"
      sp = f"{r['step_p']:.4f}" if r["step_p"] is not None else ""
      body.append([
        r["name"],
        r["group"],
        r["arm"],
        mi,
        r["L"],
        r["d"],
        f"{r['heads']}×{r['head_dim']}",
        r["pos"],
        loops,
        f"{r['params'] / 1e6:.2f}M",
        r["seed"],
        r["hw"],
        r["precision"],
        fmt_k(r),
        r["k90"],
        r["status"],
        r["stop_reason"],
        tok,
        sp,
      ])
    parts.append(md_table(head, body))
  parts.append("\n## Stitching (post-training layer repetition), per model and screen\n")
  parts.append(
    "Baseline = identity schedule; schedules = all windows tested; ≥/> baseline = schedules whose k\\* is at "
    "least / strictly above the baseline. Confirm files report accuracy at fine k on fresh paired samples "
    "(n = 1024) instead of k\\*. Every schedule is in `stitch_all.csv`.\n"
  )
  parts.append(
    md_table(
      ["family", "model", "baseline k*", "schedules", "best k* (window)", "median k*", "≥ base", "> base"],
      [
        [
          s["family"],
          s["model"],
          s["baseline"],
          s["n_schedules"],
          s["best"],
          s.get("median", ""),
          s.get("n_ge_baseline", ""),
          s.get("n_gt_baseline", ""),
        ]
        for s in stitch
      ],
    )
  )
  (out / "runs_master.md").write_text("\n".join(parts) + "\n")

  lines = [
    "# Runs not included in the master table\n",
    "The only criterion for leaving a run out is that it has no final evaluation (`final.json`). Nothing else is "
    "filtered: pilots, smoke tests, LR searches and superseded cells are all in `runs_master.md` with their role.\n",
  ]
  lines.append(
    md_table(
      ["family", "name", "reason", "last step", "last k_cur", "last periodic k*"],
      [[m["family"], m["name"], m["reason"], m["last_step"], m["last_k_cur"], m["last_k_star"]] for m in missing],
    )
  )
  known = {f"{m['family']}/{m['name']}" for m in missing}
  for a in audit:
    for n in a["missing"]:
      if f"{a['experiment']}/{n}" not in known:
        known.add(f"{a['experiment']}/{n}")
        why = PENDING.get(a["experiment"], "no run directory on disk")
        lines.append(f"| {a['experiment']} | {n} | defined in {a['config']}, {why} |  |  |  |")
  lines.append("\n**Notes.**\n")
  lines += [f"- `{k}`: {v}" for k, v in NOTES.items()]
  pending = [p for a in audit for p in a["missing"]]
  lines.append(
    f"\n## Config audit\n\nEvery cell of every grid config under `configs/strand_b` ({sum(a['cells'] for a in audit)} "
    f"cells in {len(audit)} configs; some configs are splits of others and share cells) was checked for a "
    f"`final.json`. Cells without one: {len(set(pending))}. Stitching and smoke runs are launched by scripts, "
    "not grid configs, and are all in the master table.\n"
  )
  lines.append(
    md_table(
      ["config", "experiment", "cells", "without final.json"],
      [[a["config"], a["experiment"], a["cells"], ", ".join(a["missing"])] for a in audit],
    )
  )
  (out / "not_included.md").write_text("\n".join(lines) + "\n")


def write_manifest(root: Path, out: Path) -> str:
  lines = []
  for f in sorted(root.rglob("*")):
    if f.is_file() and (f.suffix in (".json", ".txt") or f.name == "metrics.jsonl"):
      lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root.parent.parent)}")
  text = "\n".join(lines) + "\n"
  (out / "manifest.sha256").write_text(text)
  return hashlib.sha256(text.encode()).hexdigest()


HW_SHORT = {M4: "M4", M1: "M1", PRO: "PRO6000", G4090: "4090", G5090: "5090"}


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", type=Path, default=RUNS_DIR / "strand_b")
  ap.add_argument("--out", type=Path, default=Path("research_notes/strand_b_results"))
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  rows, missing = training_rows(args.root)
  prov_rows = provenance(args.root.parent)
  write_provenance(prov_rows, args.out)
  prov = {(p["family"], p["name"]): p for p in prov_rows}
  for r in rows:
    p = prov.get((r["family"], r["name"]), {})
    r["hardware"] = p.get("hardware", "unknown")
    r["hardware_path"] = p.get("hardware_path", "")
    r["torch"] = p.get("torch", "")
    r["hw_basis"] = p.get("basis", "unknown")
    short = [HW_SHORT.get(h.split(" from step")[0], h) for h in r["hardware_path"].split(" → ")] if p else ["?"]
    r["hw"] = "→".join(short) + ("*" if r["hw_basis"] == "inferred" else "")
  srows = stitch_rows(args.root)
  digest = write_manifest(args.root, args.out)
  write_csv(args.out / "runs_master.csv", rows)
  write_csv(args.out / "stitch_all.csv", srows)
  write_markdown(args.out, rows, missing, stitch_summary(srows), config_audit(args.root), digest)
  print(f"{len({(r['family'], r['name']) for r in rows})} runs ({len(rows)} rows), {len(missing)} not included, {len(srows)} stitch schedules -> {args.out}")


if __name__ == "__main__":
  main()
