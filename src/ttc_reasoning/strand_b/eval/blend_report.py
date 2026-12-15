"""Blend tables: H1 interference, H3 routing, H4 S5 transfer.

Reads `runs/strand_b/blend/*/final.json` (written by `train/blend.py`) and
writes `research_notes/strand_b_results/blend_results.md` plus `blend_runs.csv`.
This is separate from `results_table.py`: a blend cell has one curve per group,
while the master table's contract is one group per cell.  `results_table`
skips the `blend` family explicitly instead of silently expanding it.

    python -m ttc_reasoning.strand_b.eval.blend_report
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from ttc_reasoning.common.paths import RUNS_DIR

FAMILY = "blend"


def median(xs):
  xs = [x for x in xs if x is not None]
  return statistics.median(xs) if xs else None


def load(root: Path):
  runs = []
  for d in sorted(p for p in root.glob("*") if p.is_dir()):
    if not (d / "final.json").exists():
      continue
    cfg = json.loads((d / "config.json").read_text())
    final = json.loads((d / "final.json").read_text())
    runs.append((cfg, final, d))
  return runs


def tokens_to(final_dir: Path, group: str, k: int, threshold: float = 0.9):
  log = final_dir / "metrics.jsonl"
  if not log.exists():
    return None
  for line in log.read_text().splitlines():
    try:
      row = json.loads(line)
    except Exception:
      continue
    if row.get("event") != "probe" or row.get("group") != group:
      continue
    hit = next((r for r in row["rows"] if r["k"] == k), None)
    if hit is not None and hit["acc"] >= threshold:
      return row["tokens"]
  return None


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", default=str(RUNS_DIR.parent / "research_notes" / "strand_b_results"))
  args = ap.parse_args(argv)
  root = RUNS_DIR / "strand_b" / FAMILY
  runs = load(root) if root.exists() else []
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  lines = ["# Blend results (Z60, S4, A5, PSL(2,7) in one transformer)", "",
           f"{len(runs)} cells under `{root}`.  `k*` is the integer contiguous 0.9 horizon; "
           "`k90` is the log2-interpolated crossing; `k*_tf` is teacher-forced and `k*_greedy` is self-generated.",
           ""]
  rows = []
  for cfg, final, d in runs:
    for g, v in final["groups"].items():
      rows.append({"cell": final["name"], "stage": cfg.get("stage"), "arm": cfg.get("arm"),
                   "arch": f"L{cfg.get('n_layers')}d{cfg.get('d_model')}",
                   "seed": cfg.get("seed"), "group": g, "k_star": v["k_star"], "k90": v["k90"],
                   "k_first_fail": v["k_first_fail"], "censored": v["censored"],
                   "k_star_tf": v.get("k_star_tf"),
                   "route_acc": next((r.get("route_acc") for r in v["curve"] if r["k"] == 32), None),
                   "acc32": next((r.get("acc") for r in v["curve"] if r["k"] == 32), None),
                   "acc_oracle_route": next((r.get("acc_oracle_route") for r in v["curve"] if r["k"] == 32), None),
                   "seq_tokens": next((r.get("seq_tokens") for r in v["curve"] if r["k"] == 32), None)})
  with (out / "blend_runs.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["cell"])
    w.writeheader()
    w.writerows(rows)

  # Stage 1: single vs blend at matched per-group tokens, and blend_short at matched total.
  s1 = [r for r in runs if r[0].get("stage") == 1]
  if s1:
    by = defaultdict(dict)
    for cfg, final, _ in s1:
      for g, v in final["groups"].items():
        by[(f"L{cfg['n_layers']}d{cfg['d_model']}", g, cfg["arm"])][cfg["seed"]] = v["k_star"]
    lines += ["## Stage 1 - interference", "",
              "| arch | group | single k* | blend k* (per-group matched) | deltas | blend_short k* | deltas |",
              "|---|---|---|---|---|---|---|"]
    for arch in sorted({k[0] for k in by}):
      for g in ["Z60", "S4", "A5", "PSL27"]:
        s = by.get((arch, g, f"single_{g}"), {})
        b = by.get((arch, g, "blend"), {})
        sh = by.get((arch, g, "blend_short"), {})
        if not s or not b:
          continue
        ds = [b[x] - s[x] for x in sorted(set(s) & set(b))]
        dsh = [sh[x] - s[x] for x in sorted(set(s) & set(sh))]
        lines.append(f"| {arch} | {g} | {median(s.values())} | {median(b.values())} | "
                     f"{'|'.join(f'{x:+d}' for x in ds)} | {median(sh.values()) if sh else '-'} | "
                     f"{'|'.join(f'{x:+d}' for x in dsh) if dsh else '-'} |")
    lines += ["", "H1: every paired delta >= -1 grid step; refuted if two groups drop >= 2 steps in 2/3 seeds.", ""]

  # Stage 2: routing
  s2 = [r for r in runs if r[0].get("stage") == 2]
  if s2:
    lines += ["## Stage 2 - routing (k=32)", "",
              "| arch | arm | route acc | acc (own route) | acc (oracle route) | seq tokens | k* per group |",
              "|---|---|---|---|---|---|---|"]
    for arch in sorted({f"L{c['n_layers']}d{c['d_model']}" for c, _, _ in s2}):
      for arm in sorted({c["arm"] for c, _, _ in s2}):
        rs = [(c, f) for c, f, _ in s2 if f"L{c['n_layers']}d{c['d_model']}" == arch and c["arm"] == arm]
        if not rs:
          continue
        route = [r.get("route_acc") for _, f in rs for g, v in f["groups"].items() for r in v["curve"] if r["k"] == 32 and r.get("route_acc") is not None]
        auto = [r.get("acc") for _, f in rs for g, v in f["groups"].items() for r in v["curve"] if r["k"] == 32 and r.get("acc") is not None]
        oracle = [r.get("acc_oracle_route") for _, f in rs for g, v in f["groups"].items() for r in v["curve"] if r["k"] == 32 and r.get("acc_oracle_route") is not None]
        tok = [r.get("seq_tokens") for _, f in rs for g, v in f["groups"].items() for r in v["curve"] if r["k"] == 32 and r.get("seq_tokens") is not None]
        ks = "; ".join(f"{g}:{median([v['k_star'] for _, f in rs for gg, v in f['groups'].items() if gg == g])}"
                       for g in ["Z60", "S4", "A5", "PSL27"])
        lines.append(f"| {arch} | {arm} | {median(route)} | {median(auto)} | {median(oracle)} | {median(tok)} | {ks} |")
    lines += ["", "H3: >= 95% route accuracy in distribution; >= 90% NO_THINK on unseen Z30; "
              "on Z60 the routed arm must match cot_all accuracy at fewer tokens.", ""]

  # Stage 1 history: k*(tokens) from periodic full evals
  hist = []
  for cfg, final, d in s1:
    log = d / "evals.jsonl"
    if not log.exists():
      continue
    for line in log.read_text().splitlines():
      try:
        row = json.loads(line)
      except Exception:
        continue
      for g, v in row["groups"].items():
        hist.append([f"L{cfg['n_layers']}d{cfg['d_model']}", g, cfg["seed"], row["tokens"] / 1e9,
                     v["k_star"], v["k_star_tf"]])
  if hist:
    lines += ["## Stage 1 - k*(tokens) from periodic evals", "",
              "| arch | group | seed | tokens (B) | k* greedy | k* tf |", "|---|---|---|---|---|---|"]
    for row in sorted(hist):
      lines.append("| " + " | ".join(str(x) for x in row) + " |")
    lines.append("")

  # Stage 3: transfer
  s3 = [r for r in runs if r[0].get("stage") == 3]
  if s3:
    lines += ["## Stage 3 - held-out S5", "",
              "| arch | init | tokens to 0.9 @ k=16 (per seed) | S5 k* per seed |", "|---|---|---|---|"]
    for arch in sorted({f"L{c['n_layers']}d{c['d_model']}" for c, _, _ in s3}):
      for arm in sorted({c["arm"] for c, _, _ in s3}):
        rs = [(c, f, d) for c, f, d in s3 if f"L{c['n_layers']}d{c['d_model']}" == arch and c["arm"] == arm]
        if not rs:
          continue
        t = [tokens_to(d, "S5", 16) for _, _, d in rs]
        k = [f["groups"]["S5"]["k_star"] for _, f, _ in rs]
        lines.append(f"| {arch} | {arm} | {'|'.join('none' if x is None else f'{x/1e6:.0f}M' for x in t)} | "
                     f"{'|'.join(map(str, k))} |")
    lines += ["", "H4: blend_init tokens_to_16 <= 0.67 x random; tax if >= 1.5x.", ""]

  (out / "blend_results.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
