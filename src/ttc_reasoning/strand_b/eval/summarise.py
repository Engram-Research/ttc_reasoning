"""Summarise finished B1 cells: k* and accuracy curve per cell, plus the Phase 0 gate checks.

python -m ttc_reasoning.strand_b.eval.summarise runs/strand_b/b1_pilot
"""

import argparse
import json
from pathlib import Path


def load(root: Path) -> list[dict]:
  rows = []
  for f in sorted(root.glob("*/final.json")):
    final = json.loads(f.read_text())
    cfg = json.loads((f.parent / "config.json").read_text())
    rows.append({**cfg, **final})
  return rows


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("root", type=Path)
  args = ap.parse_args()
  rows = load(args.root)
  if not rows:
    print("no finished cells")
    return
  ks = sorted({int(k) for r in rows for k in r["acc"]})
  budget = [r["name"] for r in rows if r.get("stop_reason") == "budget"]
  if budget:
    print(f"k* is a lower bound (budget exhausted while advancing): {', '.join(budget)}\n")
  print(f"{'cell':<34} {'k*':>4} {'p':>6} " + " ".join(f"{'k=' + str(k):>6}" for k in ks) + f" {'min':>5} stop")
  for r in rows:
    p = f"{r['step_p']:.3f}" if "step_p" in r else "-"
    accs = " ".join(f"{r['acc'].get(str(k), float('nan')):6.3f}" for k in ks)
    print(f"{r['name']:<34} {r['k_star']:>4} {p:>6} {accs} {r['train_s'] / 60:5.1f} {r.get('stop_reason', '-')}")

  print("\nPhase 0 gate")
  single = [r for r in rows if r["acc"].get("1", 0) < 0.99]
  print(
    f"  single-step acc >= 0.99 at k=1: {'PASS' if not single else 'FAIL: ' + ', '.join(r['name'] for r in single)}"
  )
  z60_direct = [r for r in rows if r["group"] == "Z60" and r["fmt"] == "direct"]
  if z60_direct:
    best = max(z60_direct, key=lambda r: r["k_star"])
    a5_direct = max((r["k_star"] for r in rows if r["group"] == "A5" and r["fmt"] == "direct"), default=0)
    print(f"  Z60 direct best k* = {best['k_star']} ({best['name']}); A5 direct best k* = {a5_direct}")
    print("  Z60 learnable by D: " + ("PASS" if best["k_star"] >= 8 else "FAIL -> try curriculum tuning or Z63"))


if __name__ == "__main__":
  main()
