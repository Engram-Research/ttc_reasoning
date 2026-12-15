"""One figure per architecture: every training format (direct/dense/filler/cot/cot_echo/...) of the same
(task, model/init, pos, L, d, heads, head_dim, d_ff_mult, k_train_max, n_unique, precision), all seeds and patiences.

Panels: accuracy at the probe length k_probe vs train step / train tokens / train hours, and the final (or latest)
accuracy-vs-k curve. k_probe is the smallest evaluated k above the best k* in the group (the first length nobody
in the group solves), so the curves show who gets closest to the frontier and when. Scatter only.
Running cells (no final.json) are drawn hollow from their latest metrics.

  uv run python -m ttc_reasoning.strand_b.eval.plot_by_arch [--min-arms 1]
"""

import argparse

import numpy as np
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.ticker import NullFormatter


def tidy(fig):
  for a in fig.axes:
    a.xaxis.set_minor_formatter(NullFormatter())
    a.yaxis.set_minor_formatter(NullFormatter())

from ttc_reasoning.strand_b.eval.results_table import BLEND_FAMILIES, PANEL, model_name

ROOT = Path("runs/strand_b")
OUT = Path("research_notes/strand_b_results/figures/by_arch")
ARM_COLOR = {"direct": "#1f77b4", "dense": "#2ca02c", "filler": "#9467bd", "cot": "#d62728",
             "cot_echo": "#ff7f0e", "dint": "#8c564b"}
PAT_MARK = {1: "o", 4: "s"}


def load_runs():
  runs = []
  for d in sorted(p for p in ROOT.glob("*/*") if p.is_dir()):
    if d.parent.name in BLEND_FAMILIES:  # one curve per group, not one per run
      continue
    cf, mf = d / "config.json", d / "metrics.jsonl"
    if not cf.exists() or not mf.exists() or not mf.stat().st_size:
      continue
    cfg = json.loads(cf.read_text())
    rows = []
    for line in mf.read_text().splitlines():
      try:
        r = json.loads(line)
      except json.JSONDecodeError:
        continue
      if "acc" in r:
        rows.append(r)
    if not rows:
      continue
    fin = json.loads((d / "final.json").read_text()) if (d / "final.json").exists() else None
    m = model_name(cfg)
    task = cfg.get("group") or cfg.get("task") or re.match(r"[A-Za-z0-9]+", d.name).group(0)
    if m:
      L, dm, h = PANEL.get(m, (0, 0, 0))
      hd = dm // h if h else 0
    else:
      L, dm, h = cfg.get("n_layers", 0), cfg.get("d_model", 0), cfg.get("n_heads", 0)
      hd = cfg.get("head_dim") or (dm // h if h else 0)
    arm = cfg.get("fmt") or re.search(r"_(direct|dense|filler|cot_echo|cot)_", d.name + "_")
    arm = arm if isinstance(arm, str) else (arm.group(1) if arm else "?")
    if fin and "parent" in fin:
      arm = "dint"
    prec = "bf16" if cfg.get("amp") == "bf16" or d.name.endswith("_bf16") else "fp32"
    key = (task, m or "scratch", cfg.get("init", "") if m else "", cfg.get("pos", "rope"), L, dm, h, hd,
           cfg.get("d_ff_mult", 4) if not m else "", cfg.get("k_train_max"), cfg.get("n_unique", 0), prec)
    pat = 4 if cfg.get("stage_patience", 6000) >= 24000 else 1
    tpb = cfg.get("tokens_per_batch", 16384)
    last = rows[-1]
    acc_final = {int(k): v for k, v in (fin["acc"] if fin else last["acc"]).items()
                 if k.isdigit() and isinstance(v, (int, float))}
    if not acc_final:
      continue  # extrapolation families store acc per split, not per k
    runs.append(dict(dir=d, family=d.parent.name, key=key, arm=arm, seed=cfg.get("seed"), pat=pat,
                     rows=rows, tpb=tpb, final=fin is not None, acc_final=acc_final,
                     k_star=(fin or last).get("k_star", 0), params=(fin or {}).get("params", cfg.get("params"))))
  return runs


DROP = (3, 6, 7, 11)  # pos, heads, head_dim, precision are encoded inside the figure, not split into separate figures


def gkey(k):
  return tuple(v for i, v in enumerate(k) if i not in DROP)


def key_label(g):
  task, model, init, L, d, ff, cap, loops = g
  s = f"{task} {model}{'@' + init if init else ''} L{L} d{d}"
  s += f" ff{ff}" if ff not in ("", 4) else ""
  s += f" loops{loops}" if loops else ""
  return s + f" k{cap}"


def shade(hexc, frac):
  """frac 0 = light, 1 = full colour/darker."""
  import matplotlib.colors as mc
  r, g, b = mc.to_rgb(hexc)
  w = 0.6 * (1 - frac)
  dk = 0.35 * frac
  return tuple(min(1, max(0, (x + (1 - x) * w) * (1 - dk))) for x in (r, g, b))


def series(r):
  k = r["key"]
  return f"{r['arm']} {r['pat']}x h{k[6]}x{k[7]} {k[3]}" + (" bf16" if k[11] == "bf16" else "")


def slug(k):
  return re.sub(r"[^A-Za-z0-9.@-]+", "_", key_label(k)).strip("_")


def next_k(r):
  above = [q for q in sorted(r["acc_final"]) if q > r["k_star"]]
  return above[0] if above else max(r["acc_final"])


def plot_group(k, rs, path):
  fig, ax = plt.subplots(2, 4, figsize=(21, 8.5))
  xs = [("step", lambda r, x: x["step"]), ("train tokens", lambda r, x: x["step"] * r["tpb"]),
        ("train hours", lambda r, x: x.get("elapsed_s", 0) / 3600)]
  Ls = sorted({r["key"][6] for r in rs})
  frac = {L: 0.3 + 0.7 * i / (len(Ls) - 1) if len(Ls) > 1 else 1.0 for i, L in enumerate(Ls)}
  seen = set()
  order = sorted(rs, key=lambda r: (r["arm"], r["key"][6], r["key"][3], r["pat"], r["seed"] or 0))
  for r in order:
    c = shade(ARM_COLOR.get(r["arm"], "#7f7f7f"), frac[r["key"][6]])
    mk = PAT_MARK[r["pat"]]
    fc = c if r["key"][3] != "nope" else "none"
    lab = series(r)
    lab, _ = (None if lab in seen else lab), seen.add(lab)
    kw = dict(marker=mk, facecolors=fc, edgecolors=c, linewidths=0.6)
    kp = next_k(r)
    pts = [x for x in r["rows"] if isinstance(x["acc"].get(str(kp)), (int, float))]
    for i, (_, f) in enumerate(xs):
      ax[0][i].scatter([f(r, x) for x in r["rows"]], [max(x.get("k_star", 0), 0.7) for x in r["rows"]], s=6,
                       alpha=0.45, label=lab if i == 0 else None, **kw)
      ax[1][i].scatter([f(r, x) for x in pts], [x["acc"][str(kp)] for x in pts], s=6, alpha=0.45, **kw)
    kk = sorted(r["acc_final"])
    ax[0][3].scatter(kk, [r["acc_final"][q] for q in kk], s=18, alpha=0.8, **kw)
    ax[1][3].scatter([r["k_star"] or 0.7], [r["rows"][-1]["step"] * r["tpb"]], s=30, alpha=0.8, **kw)
  for i, (name, _) in enumerate(xs):
    for j in (0, 1):
      ax[j][i].set_xlabel(name)
      if i == 1:
        ax[j][i].set_xscale("log")
      if i == 0:
        ax[j][i].ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
    ax[0][i].set_yscale("log", base=2)
    ax[0][i].set_ylabel("k* during training")
    ax[1][i].set_ylabel("acc at run's next k above its final k*")
    ax[1][i].set_ylim(-0.03, 1.03)
  ax[0][3].set_xscale("log", base=2)
  ax[0][3].axhline(0.9, color="k", lw=0.5, ls=":")
  ax[0][3].set_xlabel("word length k")
  ax[0][3].set_ylabel("final (or latest*) acc")
  ax[0][3].set_ylim(-0.03, 1.03)
  ax[1][3].set_xscale("log", base=2)
  ax[1][3].set_yscale("log")
  ax[1][3].yaxis.set_major_formatter(matplotlib.ticker.LogFormatterSciNotation(labelOnlyBase=False))
  ax[1][3].set_xlabel("final k*")
  ax[1][3].set_ylabel("train tokens used")
  fig.legend(*ax[0][0].get_legend_handles_labels(), loc="center right", fontsize=6, markerscale=2.5, ncol=1 if len(seen) <= 40 else 2,
             title="format patience heads pos\n(o 1x, s 4x; hollow nope;\ndarker = more heads)", title_fontsize=7)
  per = defaultdict(list)
  for r in order:
    per[series(r)].append(f"{r['k_star']}{'' if r['final'] else '*'}")
  items = [f"{a}: {' '.join(v)}" for a, v in per.items()]
  ks_txt = "\n".join(";  ".join(items[i:i + 6]) for i in range(0, len(items), 6))
  fams = ", ".join(sorted({r["family"] for r in rs}))
  fig.suptitle(f"{key_label(k)}   n={len(rs)}   families: {fams}\nfinal k* per series (seeds; * running):\n{ks_txt}",
               fontsize=7.5)
  tidy(fig)
  ax[1][3].yaxis.set_minor_formatter(matplotlib.ticker.LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(2, 0.5)))
  fig.tight_layout(rect=(0, 0, 0.88 if len(seen) <= 40 else 0.8, 1))
  fig.savefig(path, dpi=100)
  plt.close(fig)


def plot_summary(runs, path):
  done = [r for r in runs if r["final"]]
  tasks = sorted({r["key"][0] for r in done})
  feats = [("params", lambda r: r["params"]), ("layers L", lambda r: r["key"][4]),
           ("d_model", lambda r: r["key"][5]), ("head_dim", lambda r: r["key"][7]),
           ("k_train_max", lambda r: r["key"][9]), ("train tokens", lambda r: r["rows"][-1]["step"] * r["tpb"])]
  fig, ax = plt.subplots(len(tasks), len(feats), figsize=(4 * len(feats), 3 * len(tasks)), squeeze=False)
  for i, t in enumerate(tasks):
    rt = [r for r in done if r["key"][0] == t]
    for j, (name, f) in enumerate(feats):
      a = ax[i][j]
      for arm in sorted({r["arm"] for r in rt}):
        pts = [(f(r), r["k_star"]) for r in rt if r["arm"] == arm and f(r)]
        if pts:
          col = ARM_COLOR.get(arm, "#7f7f7f")
          a.scatter(*zip(*pts), s=10, alpha=0.6, color=col, label=arm)
          xv = np.log10([p[0] for p in pts])
          if len(set(xv)) >= 3:  # least-squares trend of log2 k* on log x, drawn over the arm's x range
            yv = np.log2([max(p[1], 1) for p in pts])
            b, c0 = np.polyfit(xv, yv, 1)
            xx = np.linspace(xv.min(), xv.max(), 50)
            a.plot(10 ** xx, 2 ** (b * xx + c0), color=col, lw=1.5, alpha=0.9)
      a.set_xscale("log", base=2 if name in ("layers L", "d_model", "head_dim", "k_train_max") else 10)
      a.set_yscale("log", base=2)
      a.set_xlabel(name)
      a.set_ylabel(f"{t}: final k*")
      if j == 0:
        a.legend(fontsize=6)
  tidy(fig)
  fig.tight_layout()
  fig.savefig(path, dpi=90)
  plt.close(fig)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-arms", type=int, default=1, help="only groups with at least this many formats")
  a = ap.parse_args()
  runs = load_runs()
  groups = defaultdict(list)
  for r in runs:
    groups[gkey(r["key"])].append(r)
  OUT.mkdir(parents=True, exist_ok=True)
  for old in OUT.glob("*.png"):
    old.unlink()
  idx = ["# Runs by architecture", "", "Generated by `plot_by_arch.py`. One figure per (task, model, layers, width, MLP, k_train_max, loops): all formats, head splits, "
         "rope/nope, seeds and patiences (circle 1x, square 4x, hollow nope, darker = more heads). row 1 = k* during training; row 2 = accuracy at each run's next evaluated k above its own final k*. "
         "\\* = still running.", "", "![summary](summary_kstar.png)", ""]
  for k in sorted(groups, key=key_label):
    rs = groups[k]
    arms = sorted({r["arm"] for r in rs})
    if len(arms) < a.min_arms:
      continue
    name = slug(k) + ".png"
    plot_group(k, rs, OUT / name)
    Ls = sorted({f"{r['key'][6]}x{r['key'][7]}" for r in rs}); pos = sorted({r["key"][3] for r in rs})
    idx.append(f"## {key_label(k)}\n\nformats: {', '.join(arms)}; heads: {Ls}; pos: {pos}; n={len(rs)}\n\n![]({name})\n")
  plot_summary(runs, OUT / "summary_kstar.png")
  (OUT / "index.md").write_text("\n".join(idx))
  print(f"{len(runs)} runs, {len(groups)} figures -> {OUT}")


if __name__ == "__main__":
  main()
