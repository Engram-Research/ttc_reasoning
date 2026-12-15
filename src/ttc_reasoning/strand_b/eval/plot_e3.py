"""E3 (where the depth law ends): k* vs depth for A5 direct d128 RoPE, by protocol, and the training curves of the
E3 cells (cap 512, 4x patience). Running cells are drawn from metrics.jsonl as lower bounds (hollow markers).

  python -m ttc_reasoning.strand_b.eval.plot_e3 --out research_notes/strand_b_results/figures/fig6_e3_depth.png
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from ttc_reasoning.common.paths import RUNS_DIR

ROOT = RUNS_DIR / "strand_b"
PROTOCOLS = {  # label: (experiments, k cap)
  "1x patience, cap 128": (["b1_main", "b1_groups_a5", "b1_size", "b1_depth"], 128),
  "4x patience, cap 128 (E5)": (["b1_patience4"], 128),
  "4x patience, cap 512 (E3)": (["b1_depth_form"], 512),
}


def cells(experiments):
  for exp in experiments:
    for d in sorted((ROOT / exp).glob("A5_direct_L*_d128_rope_k*_s?")):
      cfg = json.loads((d / "config.json").read_text())
      if cfg.get("n_unique"):
        continue
      if (d / "final.json").exists():
        yield cfg, json.loads((d / "final.json").read_text())["k_star"], True, d
      elif (d / "metrics.jsonl").exists():
        rows = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines() if line.startswith('{"step')]
        if rows:
          yield cfg, max(r["k_star"] for r in rows), False, d


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=Path("research_notes/strand_b_results/figures/fig6_e3_depth.png"))
  args = ap.parse_args()
  fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
  for (label, (exps, cap)), color, dx in zip(PROTOCOLS.items(), ["0.6", "tab:blue", "tab:red"], [0.95, 1.0, 1.05]):
    by_l = defaultdict(list)
    for cfg, ks, done, _ in cells(exps):
      if done:
        by_l[cfg["n_layers"]].append(ks)
      a.scatter(cfg["n_layers"] * dx, ks, s=36, color=color if done else "none", edgecolors=color, zorder=3,
                marker="o" if done else "^")
    ls = sorted(by_l)
    a.plot(ls, [median(by_l[n]) for n in ls], color=color, label=label, lw=1.5)
    a.axhline(cap, color=color, ls=":", lw=0.8)
  a.set(xscale="log", yscale="log", xlabel="depth L (layers)", ylabel="k* (90% at every k' <= k)",
        title="A5 direct, d128 RoPE: k* vs depth\n(line: median of finished cells; k* at a dotted cap is a lower bound)")
  a.set_xticks([2, 4, 6, 8, 16, 24, 32], labels=["2", "4", "6", "8", "16", "24", "32"])
  a.xaxis.set_minor_formatter(plt.NullFormatter())
  a.legend(fontsize=8, loc="upper left")
  for _, ks, done, d in cells(["b1_depth_form"]):
    rows = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines() if line.startswith('{"step')]
    n = json.loads((d / "config.json").read_text())["n_layers"]
    b.plot([r["elapsed_s"] / 3600 for r in rows], [r["k_star"] for r in rows],
           label=f"L{n}: k* {ks}" + ("" if done else " (running)"), ls="-" if done else "--")
  b.set(yscale="log", xlabel="training hours (M4 Pro and RTX PRO 6000 cells, not comparable)", ylabel="k*", title="E3 cells: k* during training (cap 512)")
  b.legend(fontsize=8)
  fig.tight_layout()
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.out, dpi=150)
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
