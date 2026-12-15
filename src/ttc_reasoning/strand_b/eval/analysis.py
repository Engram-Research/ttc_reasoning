"""Strand B statistics and figures from the master table (results_table.py).

k* lives on a grid and is often censored, so every fit treats it as an interval on y = log2 k:
  estimate k* = g_i        y in [log2 g_i, log2 g_{i+1})   (the 0.9 crossing lies between grid points)
  censored k* = cap        y in [log2 cap, inf)
  lower_bound k*           y in [log2 k*, inf)            (budget stop below the cap)
  k* = 0                   y in (-inf, 0)
and is fitted by maximum likelihood with Gaussian noise (interval regression). Uncertainty is a cluster
bootstrap: resample runs (seeds) within each condition, refit, take percentiles. Medians per condition get
a seeds x instances bootstrap: per run, each grid accuracy is redrawn ~ Binomial(eval_n, acc) / eval_n and
k* recomputed, then runs are resampled.

  python -m ttc_reasoning.strand_b.eval.analysis --table research_notes/strand_b_results
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

from ttc_reasoning.strand_b.eval.kstar import k_star

GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
ORDER = {"A5": 60, "Z60": 60, "S4": 24, "PSL27": 168}
RNG = np.random.default_rng(20261127)
N_BOOT = 2000

# dataviz reference palette (light): surface, text, categorical slots 1-3, sequential blue ramp
SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]
SEQ = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ)


def seq_color(i: int, n: int) -> tuple:
  return SEQ_CMAP(i / max(n - 1, 1))


def load(table: Path) -> list[dict]:
  rows = []
  for r in csv.DictReader((table / "runs_master.csv").open()):
    for f in ("L", "d", "heads", "head_dim", "n_unique", "k_star", "cap", "eval_n"):
      r[f] = int(r[f])
    r["params"] = int(r["params"])
    r["curve"] = {int(k): v for k, v in json.loads(r["curve"]).items()}
    rows.append(r)
  return rows


def interval(r: dict) -> tuple[float, float]:
  k = r["k_star"]
  if k == 0:
    return -np.inf, 0.0
  if r["status"] != "estimate":
    return math.log2(k), np.inf
  nxt = next((g for g in GRID if g > k), k * 1.5)
  return math.log2(k), math.log2(nxt)


def interval_fit(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
  """MLE of y = X beta + N(0, sigma^2) with y observed only as [lo, hi). Returns beta, log sigma."""

  def nll(theta):
    beta, s = theta[:-1], math.exp(theta[-1])
    mu = X @ beta
    p = stats.norm.cdf((hi - mu) / s) - stats.norm.cdf((lo - mu) / s)
    return -np.log(np.clip(p, 1e-300, None)).sum()

  mid = np.where(np.isfinite(hi), (lo + np.where(np.isfinite(hi), hi, lo)) / 2, lo + 0.5)
  mid = np.where(np.isfinite(lo), mid, hi - 0.5)
  beta0 = np.linalg.lstsq(X, mid, rcond=None)[0]
  res = optimize.minimize(nll, np.r_[beta0, 0.0], method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6})
  return res.x, res.fun


def design(rows: list[dict], cols) -> np.ndarray:
  return np.array([[1.0] + [c(r) for c in cols] for r in rows])


def fit_with_ci(rows: list[dict], cols, cluster) -> dict:
  """Point fit plus cluster bootstrap (resample runs within each cluster key) percentiles."""
  X = design(rows, cols)
  lo, hi = map(np.array, zip(*(interval(r) for r in rows)))
  theta, nll = interval_fit(X, lo, hi)
  groups = defaultdict(list)
  for i, r in enumerate(rows):
    groups[cluster(r)].append(i)
  boots = []
  for _ in range(N_BOOT // 4):  # Nelder-Mead per replicate is the cost; 500 replicates
    idx = np.concatenate([RNG.choice(g, size=len(g)) for g in groups.values()])
    boots.append(interval_fit(X[idx], lo[idx], hi[idx])[0])
  boots = np.array(boots)
  k = X.shape[1]
  return {
    "theta": theta,
    "nll": nll,
    "aic": 2 * nll + 2 * (k + 1),
    "n": len(rows),
    "ci90": np.percentile(boots, [5, 95], axis=0),
    "ci95": np.percentile(boots, [2.5, 97.5], axis=0),
  }


def boot_median(runs: list[dict]) -> tuple[float, float, float]:
  """Median k* over runs with a seeds x instances bootstrap 90% CI."""
  meds = []
  for _ in range(N_BOOT):
    pick = RNG.choice(len(runs), size=len(runs))
    ks = []
    for i in pick:
      r = runs[i]
      draw = {k: RNG.binomial(r["eval_n"], a) / r["eval_n"] for k, a in r["curve"].items()}
      ks.append(k_star(draw))
    meds.append(np.median(ks))
  return float(np.median([r["k_star"] for r in runs])), *np.percentile(meds, [5, 95])


def sel(rows, **kw) -> list[dict]:
  return [
    r for r in rows if all((r[k] in v) if isinstance(v, (set, list, tuple)) else r[k] == v for k, v in kw.items())
  ]


def style(ax, xlabel: str, ylabel: str, title: str) -> None:
  ax.set_facecolor(SURFACE)
  ax.figure.set_facecolor(SURFACE)
  for s in ("top", "right"):
    ax.spines[s].set_visible(False)
  for s in ("left", "bottom"):
    ax.spines[s].set_color(INK2)
    ax.spines[s].set_linewidth(0.8)
  ax.tick_params(colors=INK2, labelsize=9)
  ax.grid(True, color=GRIDC, linewidth=0.6)
  ax.set_axisbelow(True)
  ax.set_xlabel(xlabel, color=INK2, fontsize=10)
  ax.set_ylabel(ylabel, color=INK2, fontsize=10)
  ax.set_title(title, color=INK, fontsize=11, loc="left")


def log2_axis(ax, ticks=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512)) -> None:
  ax.set_yscale("log", base=2)
  ax.set_yticks(list(ticks))
  ax.set_yticklabels([str(t) for t in ticks])


def jitter(n: int, width: float = 0.25) -> np.ndarray:
  return np.linspace(-width, width, n) if n > 1 else np.zeros(1)


def ystar(r: dict) -> float:
  return max(r["k_star"], 0.75)  # k* = 0 drawn just below 1


def scatter_runs(ax, runs, x, color, label, marker="o") -> None:
  by_x = defaultdict(list)
  for r in runs:
    by_x[x(r)].append(r)
  for xv, rs in sorted(by_x.items()):
    for dx, r in zip(jitter(len(rs), 0.18 if isinstance(xv, int) and xv < 40 else 0.03 * xv), rs):
      open_ = r["status"] != "estimate"
      ax.scatter(
        xv + dx,
        ystar(r),
        s=34,
        marker="^" if open_ else marker,
        facecolors=SURFACE if open_ else color,
        edgecolors=color,
        linewidths=1.4,
        zorder=3,
      )
  if label:
    ax.scatter([], [], s=34, marker=marker, color=color, label=label)


def summary(ax, runs, x, color, half: float = 0.24) -> None:
  """Median over seeds (horizontal tick) and min–max range (vertical whisker) per x, drawn behind the
  points. Censored seeds enter at their lower bound, so the summary is a lower bound where any is open."""
  by_x = defaultdict(list)
  for r in runs:
    by_x[x(r)].append(ystar(r))
  for xv, ys in by_x.items():
    if len(ys) < 2:
      continue
    ax.vlines(xv, min(ys), max(ys), color=color, linewidth=1.2, alpha=0.45, zorder=2)
    ax.hlines(np.median(ys), xv - half, xv + half, color=color, linewidth=2.2, alpha=0.8, zorder=2)


# ---------------------------------------------------------------- analyses


def depth_rows(rows, group="A5", pos="rope", d=128, extra_precision=True) -> list[dict]:
  fams = {"b1_main", "b1_size", "b1_depth", "b1_groups"} | ({"b1_precision"} if extra_precision else set())
  return [
    r
    for r in sel(rows, group=group, arm="direct", model="scratch", pos=pos, d=d, n_unique=0, precision="fp32")
    if r["family"] in fams and r["heads"] * r["head_dim"] == d and r["head_dim"] in (64, 32)
  ]


def fmt_ci(theta, ci, i, nd=3) -> str:
  return f"{theta[i]:.{nd}f} [{ci[0][i]:.{nd}f}, {ci[1][i]:.{nd}f}]"


def depth_law(rows, out: list[str]) -> dict:
  out.append("## F1. Depth law: log₂ k\\* = a + b·L (direct arm, interval regression)\n")
  out.append(
    "b is the gain in log₂ k\\* per layer, so 2^b is the factor on k\\* per added layer. CIs are cluster-bootstrap "
    "percentiles (500 replicates, runs resampled within each depth). Decision rule B-C2(i) asks for the 90% CI of "
    "b to exclude 0.\n"
  )
  out.append("| data | L range | runs | a | b (90% CI) | b (95% CI) | σ | 2^b |\n|---|---|---|---|---|---|---|---|")
  specs = [
    ("A5 RoPE d128, all depths", depth_rows(rows), None),
    ("A5 RoPE d128, L ≤ 8", depth_rows(rows), (2, 8)),
    ("A5 RoPE d128, L 2–16 (the S4 / PSL(2,7) depth range)", depth_rows(rows), (2, 16)),
    ("A5 RoPE d128, L 8–24", depth_rows(rows), (8, 24)),
    ("A5 RoPE d128, without b1_precision replicates", depth_rows(rows, extra_precision=False), None),
    ("A5 NoPE d128", depth_rows(rows, pos="nope"), None),
    ("S4 RoPE d128", depth_rows(rows, group="S4"), None),
    ("S4 RoPE d64", depth_rows(rows, group="S4", d=64), None),
    ("PSL(2,7) RoPE d128", depth_rows(rows, group="PSL27"), None),
    ("PSL(2,7) RoPE d64", depth_rows(rows, group="PSL27", d=64), None),
    ("Z60 RoPE d128", depth_rows(rows, group="Z60"), None),
  ]
  fits = {}
  for name, rs, rng in specs:
    if rng:
      rs = [r for r in rs if rng[0] <= r["L"] <= rng[1]]
    f = fit_with_ci(rs, [lambda r: r["L"]], cluster=lambda r: r["L"])
    fits[name] = (f, rs)
    th = f["theta"]
    Ls = sorted({r["L"] for r in rs})
    if math.exp(th[2]) < 0.05 or f["ci95"][1][1] - f["ci95"][0][1] > 2:
      out.append(f"| {name} | {Ls[0]}–{Ls[-1]} | {f['n']} | not identified | | | | |")
      continue
    out.append(
      f"| {name} | {Ls[0]}–{Ls[-1]} | {f['n']} | {th[0]:.2f} | {fmt_ci(th, f['ci90'], 1)} | "
      f"{fmt_ci(th, f['ci95'], 1)} | {math.exp(th[2]):.2f} | {2 ** th[1]:.2f} |"
    )
  out.append(
    "\n*Not identified*: Z60 is at or near the cap from L2 (most runs censored), and PSL(2,7) at d64 is at "
    "k\\* ≤ 2 at every depth (no variation to fit). Both are in T1 with their raw values.\n"
  )
  return fits


def width_effect(rows, out: list[str]) -> None:
  out.append("## F2. Width at fixed depth: log₂ k\\* = a + b·L + c·log₂ d (A5 direct, RoPE and NoPE separately)\n")
  out.append(
    "Data: every A5 direct from-scratch untied cell with default heads (head_dim 64; d64 has 1 head) at "
    "L ∈ {4, 8} where more than one width was trained, plus the aspect-ratio cells. "
    "B-C2(ii) asks for the CI of c to include 0.\n"
  )
  out.append("| data | runs | b (per layer) | c (per doubling of d), 90% CI | c, 95% CI |\n|---|---|---|---|---|")
  for pos in ("rope", "nope"):
    rs = [
      r
      for r in sel(rows, group="A5", arm="direct", model="scratch", pos=pos, n_unique=0, precision="fp32")
      if r["family"] in {"b1_main", "b1_size", "b1_aspect"} and r["head_dim"] == 64 and r["L"] in (4, 8)
    ]
    f = fit_with_ci(rs, [lambda r: r["L"], lambda r: math.log2(r["d"])], cluster=lambda r: (r["L"], r["d"]))
    th = f["theta"]
    out.append(
      f"| {pos}, L4/L8 × d64/128/256 | {f['n']} | {th[1]:.3f} | {fmt_ci(th, f['ci90'], 2)} | "
      f"{fmt_ci(th, f['ci95'], 2)} |"
    )
  out.append("")


def params_vs_depth(rows, out: list[str]) -> tuple[list[dict], dict]:
  out.append("## F3. Parameters versus depth as predictors of k\\* (A5 direct, from scratch)\n")
  out.append(
    "Data: every untied A5 direct RoPE cell trained from scratch at Tier X and M (Stage 1, size, depth, aspect, "
    "heads, precision fp32, Tier M). Interval-regression models of log₂ k\\* are compared by AIC (lower "
    "is better; ΔAIC > 10 is decisive) and by Spearman ρ of the predictor with k\\*. The last three add "
    "curvature in depth (log₂ L) and split parameters into width and heads. In these data heads and attention "
    "width vary together (b1_heads widens attention or splits it, never both), so the heads and width "
    "coefficients are not separately identified; `b1_shapes` separates them.\n"
  )
  rs = [
    r
    for r in sel(rows, group="A5", arm="direct", model="scratch", pos="rope", n_unique=0)
    if r["family"] in {"b1_main", "b1_size", "b1_depth", "b1_aspect", "b1_heads", "b1_precision", "m_shapes"}
    and not (r["family"] == "b1_precision" and r["precision"] == "bf16")
  ]
  models = {
    "depth: a + b·L": [lambda r: r["L"]],
    "params: a + c·log₂ P": [lambda r: math.log2(r["params"])],
    "both: a + b·L + c·log₂ P": [lambda r: r["L"], lambda r: math.log2(r["params"])],
    "curved depth: a + b·log₂ L": [lambda r: math.log2(r["L"])],
    "curved + params: a + b·log₂ L + c·log₂ P": [lambda r: math.log2(r["L"]), lambda r: math.log2(r["params"])],
    "curved + width + heads: a + b·log₂ L + c·log₂ d + e·log₂ h": [
      lambda r: math.log2(r["L"]),
      lambda r: math.log2(r["d"]),
      lambda r: math.log2(r["heads"]),
    ],
  }
  out.append("| model | runs | coefficients (90% CI) | σ | AIC |\n|---|---|---|---|---|")
  fits = {}
  for name, cols in models.items():
    f = fit_with_ci(rs, cols, cluster=lambda r: (r["family"], r["L"], r["d"], r["heads"]))
    fits[name] = f
    th = f["theta"]
    coefs = ", ".join(fmt_ci(th, f["ci90"], i) for i in range(1, len(cols) + 1))
    out.append(f"| {name} | {f['n']} | {coefs} | {math.exp(th[-1]):.2f} | {f['aic']:.1f} |")
  y = [r["k_star"] for r in rs]
  rho_L = stats.spearmanr([r["L"] for r in rs], y)
  rho_P = stats.spearmanr([r["params"] for r in rs], y)
  out.append(
    f"\nSpearman ρ(L, k\\*) = {rho_L.statistic:.2f} (p = {rho_L.pvalue:.1e}); ρ(params, k\\*) = "
    f"{rho_P.statistic:.2f} (p = {rho_P.pvalue:.1e}); n = {len(rs)} runs. Censored and budget-stopped "
    "cells enter Spearman at their reported k\\*.\n"
  )
  return rs, fits


def sigmoid(logk, m, s, chance):
  return chance + (1 - chance) / (1 + np.exp((logk - m) / s))


def fit_edge(curve: dict[int, float], chance: float) -> tuple[float, float, float, float] | None:
  """Logistic edge of one accuracy curve: (m, s, RMSE, R^2), or None if the fit fails."""
  xs = np.array([math.log2(k) for k in curve])
  ys = np.array(list(curve.values()))
  try:
    (m, s), _ = optimize.curve_fit(
      lambda x, m, s: sigmoid(x, m, s, chance),
      xs,
      ys,
      p0=[xs[np.argmin(np.abs(ys - 0.5))], 0.3],
      bounds=([-2, 0.01], [12, 5]),
      maxfev=20000,
    )
  except RuntimeError:
    return None
  pred = sigmoid(xs, m, s, chance)
  r2 = 1 - np.sum((ys - pred) ** 2) / max(np.sum((ys - ys.mean()) ** 2), 1e-12)
  return m, s, float(np.sqrt(np.mean((pred - ys) ** 2))), float(r2)


def curve_fits(rows, out: list[str]) -> dict:
  c = 1 / 60
  q = math.log((0.9 - c) / 0.1)  # acc(k90) = 0.9  <=>  log2 k90 = m - q*s; q = 2.18 for c = 1/60
  out.append("## F4. Accuracy against k: logistic edge per run (A5 direct, RoPE, d128)\n")
  out.append(
    "Model: acc(k) = c + (1 − c) / (1 + exp((log₂ k − m)/s)), chance c = 1/60 fixed, fitted per run to its 14 "
    "grid points by least squares. m is the log₂ k of the midpoint between chance and 1; s is the width of the "
    "cliff in log₂ k; the 0.9 point is k₉₀ = 2^(m − s·ln((0.9 − c)/0.1)) = 2^(m − 2.18·s). "
    "Columns give medians over runs; R² and RMSE are per-run goodness of fit. Runs still at accuracy ≥ 0.9 at "
    "the cap have no crossing in range and their m is a lower bound.\n"
  )
  out.append(
    "| L | runs | median m (log₂ k) | median s | median k₉₀ | min R² | median R² | median RMSE |\n"
    "|---|---|---|---|---|---|---|---|"
  )
  rs = depth_rows(rows)
  fits = {}
  for L in sorted({r["L"] for r in rs}):
    g = [r for r in rs if r["L"] == L]
    per = [(r, fit_edge(r["curve"], c)) for r in g]
    per = [(r, f) for r, f in per if f is not None]
    m, sd, rmse, r2 = (np.array([f[i] for _, f in per]) for i in range(4))
    k90 = 2 ** (m - q * sd)
    fits[L] = per
    out.append(
      f"| {L} | {len(per)} | {np.median(m):.2f} | {np.median(sd):.3f} | {np.median(k90):.1f} | {r2.min():.3f} | "
      f"{np.median(r2):.3f} | {np.median(rmse):.3f} |"
    )
  out.append(
    "\nThe curves are cliffs: accuracy is ≈ 1 up to the edge and ≈ chance one grid step later. Caveat: on the "
    "default grid most runs have no point inside the transition, so s is only bounded above (by the grid spacing, ≈ "
    "0.4–0.6 log₂ units) and the near-perfect R² reflects the two-level shape, not a validated functional form. m "
    "is well determined (to within one grid interval); s needs the fine-k evaluations (n ≥ 2048) that §6.7 of the "
    "protocol calls for, which exist so far only for the stitching confirmations.\n"
  )
  return fits


def medians_table(rows, out: list[str]) -> None:
  out.append("## T1. Median k\\* per condition with seeds × instances bootstrap (90% CI)\n")
  out.append(
    "Every condition with ≥ 2 runs, pilots and smoke tests excluded from this summary only (they are in the "
    "master table). `≥` marks conditions where any run is censored or budget-stopped; the median is then a "
    "lower bound.\n"
  )
  out.append(
    "| family | group | arm | model (init) | L | d | heads | pos | loops | prec | MLP | lr | runs | k\\* per run | "
    "median [90% CI] |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
  )
  cond = defaultdict(list)
  for r in rows:
    if r["role"].startswith(("pilot", "smoke")):
      continue
    key = (
      r["family"],
      r["group"],
      r["arm"],
      f"{r['model']} ({r['init']})",
      r["L"],
      r["d"],
      f"{r['heads']}×{r['head_dim']}",
      r["pos"],
      f"{r['n_unique']}{'rr' if r['loop_sample'] == 'True' else ''}" if r["n_unique"] else "",
      r["precision"],
      f"ff{r['d_ff_mult']}" if r.get("d_ff_mult") not in ("", "4", None) else "",
      r["lr"],
    )
    cond[key].append(r)
  for key, rs in sorted(cond.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][4], kv[0][5], kv[0][7])):
    if len(rs) < 2:
      continue
    med, lo, hi = boot_median(rs)
    flag = "≥" if any(r["status"] != "estimate" for r in rs) else ""
    ks = ", ".join(
      ("≥" if r["status"] != "estimate" else "") + str(r["k_star"]) for r in sorted(rs, key=lambda r: r["seed"])
    )
    out.append("| " + " | ".join(map(str, key)) + f" | {len(rs)} | {ks} | {flag}{med:g} [{lo:g}, {hi:g}] |")
  out.append("")


def replication_note(rows, out: list[str]) -> None:
  out.append("## T2. Run-to-run variation at identical configuration\n")
  out.append(
    "b1_main (M4 Pro, MPS, Python sampler) and b1_precision fp32 (RTX 4090, CUDA, vectorised sampler, torch.compile) "
    "train the same A5 L8 d128 RoPE direct cell with identical hyperparameters and seeds; only the hardware and "
    "the data stream differ; `b3_formats` (3 Dec) repeats the cell on an RTX 5090. The spread is the practical noise floor for single cells.\n"
  )
  out.append("| seed | b1_main | b1_precision fp32 | b1_precision bf16 | b3_formats (RTX 5090) |\n|---|---|---|---|---|")
  for s in ("0", "1", "2"):
    vals = []
    for fam, prec in (("b1_main", "fp32"), ("b1_precision", "fp32"), ("b1_precision", "bf16"), ("b3_formats", "fp32")):
      r = sel(rows, family=fam, group="A5", arm="direct", L=8, d=128, pos="rope", seed=s, precision=prec, heads=2)
      vals.append(str(r[0]["k_star"]) if r else "")
    out.append(f"| {s} | " + " | ".join(vals) + " |")
  out.append("")


def heads_vs_width(rows, out: list[str]) -> None:
  out.append("## F5. Heads versus attention width (E1, `b1_shapes`)\n")
  out.append(
    "Data: A5 direct L8 d128, MLP 512, from scratch, all `b1_shapes` cells (heads 1/2/4/8 at attention width "
    "128; attention width 64/128/256 at 2 heads; 4 × 64). Model: log₂ k\\* = a + b·log₂ heads + c·log₂ "
    "(heads × head_dim), interval regression, 500 cluster-bootstrap replicates over (heads, head_dim). Rule "
    "(experiments_plan.md E1): heads matter if the 90% CI of b excludes 0; 'attention width, not heads' if b's "
    "CI includes 0 and c's excludes 0; both include 0 → no effect beyond the noise floor. Platform: every seed of every "
    "shape trained on RTX PRO 6000 pods (`provenance.md`), so platform is not confounded with shape. All cells use 1× patience, "
    "which F6 shows is budget-limited for A5 at L8.\n"
  )
  out.append(
    "| pos | runs | b: per doubling of heads (90% CI) | c: per doubling of attention width (90% CI) | σ | verdict |"
  )
  out.append("|---|---|---|---|---|---|")
  for pos in ("rope", "nope"):
    rs = sel(rows, family="b1_shapes", pos=pos, L=8)
    if len(rs) < 6:
      continue
    f = fit_with_ci(
      rs,
      [lambda r: math.log2(r["heads"]), lambda r: math.log2(r["heads"] * r["head_dim"])],
      cluster=lambda r: (r["heads"], r["head_dim"]),
    )
    th, ci = f["theta"], f["ci90"]
    hb = ci[0][1] > 0 or ci[1][1] < 0
    wc = ci[0][2] > 0 or ci[1][2] < 0
    sign = ["+" if t > 0 else "−" for t in th]
    if hb:
      verdict = f"heads matter ({sign[1]})"
    else:
      verdict = f"attention width ({sign[2]}), not heads" if wc else "no effect beyond noise"
    out.append(f"| {pos} | {f['n']} | {fmt_ci(th, ci, 1)} | {fmt_ci(th, ci, 2)} | {math.exp(th[-1]):.2f} | {verdict} |")
  out.append("")


def grid_index(k: float) -> int:
  return min(range(len(GRID)), key=lambda i: abs(GRID[i] - k))


PATIENCE_REF = {"b1_main", "b1_size", "b1_depth", "b1_groups", "b1_groups_a5"}


def patience_check(rows, out: list[str]) -> None:
  out.append("## F6. 1× against 4× patience (E5, `b1_patience4`)\n")
  out.append(
    "Same cell (group, L, d, heads, RoPE, direct, cap 128, lr 1e-3), 4× stage and lr-drop patience and a 400k-step "
    "budget against the 1× cells of the Stage 1 / size / depth / group-ladder grids (all fp32). Grid steps "
    "between medians are counted on the evaluation grid. Rule (experiments_plan.md E5): ≤ 1 grid step in every "
    "group at L8/L16 → plateaus are capacity; > 1 step in any group → that group's claims are re-stated with "
    "the 4× numbers and the 1× ladder is budget-limited. A5 L24: ≥ 2 seeds at ≥ 96 → the L24 break was optimisation.\n"
  )
  out.append(
    "| group | L | d | 1× k\\* per run | 1× median | 4× k\\* per run | 4× median | grid steps | 4× tokens (B, median) |"
  )
  out.append("|---|---|---|---|---|---|---|---|---|")
  four = sel(rows, family="b1_patience4")
  for key in sorted({(r["group"], r["L"], r["d"]) for r in four}, key=lambda k: (k[0], k[2], k[1])):
    g, L, d = key
    r4 = sel(four, group=g, L=L, d=d)
    r1 = [
      r
      for r in sel(
        rows, group=g, L=L, d=d, arm="direct", model="scratch", pos="rope", n_unique=0, precision="fp32", cap=128
      )
      if r["family"] in PATIENCE_REF and r["heads"] == r4[0]["heads"] and r.get("d_ff_mult") in ("4", "")
    ]

    def ks(rs):
      return ", ".join(
        ("≥" if r["status"] != "estimate" else "") + str(r["k_star"])
        for r in sorted(rs, key=lambda r: (r["family"], r["seed"]))
      )

    m1 = float(np.median([r["k_star"] for r in r1])) if r1 else None
    m4 = float(np.median([r["k_star"] for r in r4]))
    steps = ""
    if m1 is not None:
      steps = grid_index(m4) - grid_index(m1)
    tok = np.median([float(r["tokens"]) for r in r4]) / 1e9
    flag4 = "≥" if any(r["status"] != "estimate" for r in r4) else ""
    flag1 = "≥" if any(r["status"] != "estimate" for r in r1) else ""
    out.append(
      f"| {g} | {L} | {d} | {ks(r1)} | {flag1}{m1:g} | {ks(r4)} | {flag4}{m4:g} | {steps} | {tok:.2f} |"
      if r1
      else f"| {g} | {L} | {d} |  |  | {ks(r4)} | {flag4}{m4:g} |  | {tok:.2f} |"
    )
  out.append(
    "\nA depth-law refit on the 4× cells alone is not identified: L16 and L24 are censored at the cap in every "
    "seed, leaving L8 as the only interior depth. E3 (`b1_depth_form`, cap 512) measures it: F7.\n"
  )


def ks_list(rs) -> str:
  return ", ".join(("≥" if r["status"] != "estimate" else "") + str(r["k_star"]) for r in sorted(rs, key=lambda r: r["seed"]))


def med_str(rs) -> str:
  m = float(np.median([r["k_star"] for r in rs]))
  return ("≥" if any(r["status"] != "estimate" for r in rs) else "") + f"{m:g}"


def depth_form(rows, out: list[str]) -> None:
  out.append("## F7. Depth law at 4× patience and cap 512 (E3, `b1_depth_form`)\n")
  out.append(
    "A5 direct d128 2 × 64 RoPE from scratch, the `b1_patience4` recipe (lr 1e-3, warmup 200, 4× stage and lr-drop "
    "patience) at cap 512, seeds 0 and 1, plus the review-round seeds (L24 s2, s3; L32 s2). Rule (experiments_plan.md E3): median k\\* at L32 ≥ 2 grid steps above "
    "L16 → the 1× 'break' was optimisation, refit and compare log-linear with power-law; median at L32 ≤ L16 → the "
    "single-pass limit saturates in depth. Grid steps are counted on the evaluation grid "
    f"({', '.join(str(g) for g in GRID[-6:])} at the top). The fits use only these cells (one protocol); "
    "mixing them with the 1× cells of F1 would mix budgets. L24 s3 (plateau at 215k steps, k\\* 192) and L32 s2 "
    "(plateau at 269k steps, k_cur 473, k\\* 384; accuracy at 512 is 0.79) finished on 3 Dec, after the 2 Dec tables. "
    "L24 s2 stopped on plateau at "
    "k_cur 27 with k\\* 24 after 64k steps, far below the other L24 seeds (≥ 512, 256, 192).\n"
  )
  e3 = sel(rows, family="b1_depth_form")
  if not e3:
    return
  out.append("| L | k\\* per seed | median | grid steps above L16 median |\n|---|---|---|---|")
  med = {L: float(np.median([r["k_star"] for r in sel(e3, L=L)])) for L in sorted({r["L"] for r in e3})}
  for L in sorted(med):
    rs = sel(e3, L=L)
    steps = grid_index(med[L]) - grid_index(med[16]) if 16 in med else ""
    out.append(f"| {L} | {ks_list(rs)} | {med_str(rs)} | {steps} |")
  if 16 in med and 32 in med:
    lo32 = min(r["k_star"] for r in sel(e3, L=32))
    if grid_index(med[32]) - grid_index(med[16]) >= 2:
      verdict = "≥ 2 grid steps: the 1× break was optimisation"
    elif med[32] <= med[16]:
      verdict = "saturates in depth"
    else:
      verdict = (
        f"neither branch: L32 median {med[32]:g} is above L16 ({med[16]:g}) in both seeds (min {lo32}) but "
        f"less than 2 grid steps (needs ≥ {GRID[grid_index(med[16]) + 2]}). No saturation at L16; growth from L24 "
        "to L32 is not resolved (L24 has one seed censored at 512 and one stuck at 24)"
      )
    out.append(f"\nRule outcome: {verdict}.\n")
  out.append("| model of log₂ k\\* | runs | slope (90% CI) | σ | AIC |\n|---|---|---|---|---|")
  for name, col in (("a + b·L (log-linear)", lambda r: r["L"]), ("a + b·log₂ L (power law)", lambda r: math.log2(r["L"]))):
    f = fit_with_ci(e3, [col], cluster=lambda r: r["L"])
    out.append(f"| {name} | {f['n']} | {fmt_ci(f['theta'], f['ci90'], 1)} | {math.exp(f['theta'][2]):.2f} | {f['aic']:.1f} |")
  hinge = fit_with_ci(e3, [lambda r: min(r["L"], 16), lambda r: max(r["L"] - 16, 0)], cluster=lambda r: r["L"])
  out.append(
    f"| a + b₁·min(L, 16) + b₂·max(L − 16, 0) (hinge at L16) | {hinge['n']} | b₁ {fmt_ci(hinge['theta'], hinge['ci90'], 1)}; "
    f"b₂ {fmt_ci(hinge['theta'], hinge['ci90'], 2)} | {math.exp(hinge['theta'][3]):.2f} | {hinge['aic']:.1f} |"
  )
  seg = {L: np.mean([math.log2(r["k_star"]) for r in sel(e3, L=L)]) for L in sorted({r["L"] for r in e3})}
  if {8, 16, 32} <= set(seg):
    out.append(
      f"\nSeed-mean log₂ k\\* per layer, L8 → L16: {(seg[16] - seg[8]) / 8:.3f}; L16 → L32: {(seg[32] - seg[16]) / 16:.3f} "
      "(L24 s0 is censored at 512, so a mean through L24 is not used). The single log-linear slope averages a steep "
      "L8 → L16 segment and a nearly flat L16 → L32 segment; the law is concave in L on these cells.\n"
    )
  out.append(
    "\nWith 2–4 seeds per depth, one censored, the L8 seeds a grid-factor 4 apart and L24 spanning 24 to ≥ 512, the AIC difference is "
    "indicative only (ΔAIC > 10 would be decisive). The 1× F1 slope (≈ 0.3 per layer) is not comparable: it is "
    "fitted on budget-limited cells.\n"
  )
  out.append("### Cap 128 against cap 512 at 4× patience (same recipe, `b1_patience4` vs. `b1_depth_form` / `b1_cap512_s4`)\n")
  out.append("| group | L | cap 128: k\\* per seed | median | cap 512: k\\* per seed | median |\n|---|---|---|---|---|---|")
  for g, fam in (("A5", "b1_depth_form"), ("S4", "b1_cap512_s4")):
    for L in (8, 16, 24):
      r128 = sel(rows, family="b1_patience4", group=g, L=L, d=128)
      r512 = sel(rows, family=fam, group=g, L=L, d=128)
      if r128 or r512:
        out.append(
          f"| {g} | {L} | {ks_list(r128)} | {med_str(r128) if r128 else ''} | {ks_list(r512)} | "
          f"{med_str(r512) if r512 else ''} |"
        )
  out.append(
    "\nBelow k = 128 the two recipes are identical (constant lr, same curriculum and patience; the cap only "
    "sets where the curriculum ends), and the seed numbers match. Training is not bitwise reproducible across "
    "hardware and data streams (T2), so the same seed need not take the same trajectory. S4 L16: s0 reached periodic k\\* 192 at k_cur 210, "
    "then diverged when the curriculum moved to k 315 (training loss 0.03 → 0.69, k\\* → 1; the only collapse "
    "among the 4× runs); s2 stalled at k_cur 18 and stopped on plateau with k\\* 16. Both are optimisation "
    "outcomes, not capacity readings, and the cap-512 S4 L16 median is reported with that caveat. A5 L32 s0 lost "
    "k\\* twice after a curriculum advance (to 24–64 at k_cur 210, steps 140k–160k; to 8–24 at k_cur 315, steps "
    "178k–200k, training loss up to 1.6) and recovered both times, ending at 256.\n"
  )


def heads_p4(rows, out: list[str]) -> None:
  rs4 = sel(rows, family="b1_shapes_p4", L=8)
  if not rs4:
    return
  out.append("## F5b. Heads at 4× patience (E1 follow-up, `b1_shapes_p4`)\n")
  out.append(
    "A5 direct L8 d128 RoPE, attention width fixed at 128 (heads 1 / 2 / 4 / 8 × head_dim 128 / 64 / 32 / 16), "
    "3 seeds, the `b1_patience4` recipe at cap 128. Model: log₂ k\\* = a + b·log₂ heads, interval regression, "
    "cluster bootstrap over shapes. Same rule as F5 for b. The 1× row refits F5's RoPE cells restricted to the "
    "same four shapes, so the two rows differ only in budget.\n"
  )
  out.append("| heads × head_dim | 1× k\\* per seed | 4× k\\* per seed | 4× median |\n|---|---|---|---|")
  rs1 = [r for r in sel(rows, family="b1_shapes", pos="rope", L=8) if r["heads"] * r["head_dim"] == 128]
  for h in (1, 2, 4, 8):
    a, b = sel(rs1, heads=h), sel(rs4, heads=h)
    out.append(f"| {h} × {128 // h} | {ks_list(a)} | {ks_list(b)} | {med_str(b) if b else ''} |")
  out.append("\n| budget | runs | b: per doubling of heads (90% CI) | σ | verdict |\n|---|---|---|---|---|")
  for name, rs in (("1×", rs1), ("4×", rs4)):
    if len(rs) < 6:
      continue
    f = fit_with_ci(rs, [lambda r: math.log2(r["heads"])], cluster=lambda r: r["heads"])
    th, ci = f["theta"], f["ci90"]
    v = ("heads matter (" + ("+" if th[1] > 0 else "−") + ")") if (ci[0][1] > 0 or ci[1][1] < 0) else "CI includes 0"
    out.append(f"| {name} | {f['n']} | {fmt_ci(th, ci, 1)} | {math.exp(th[-1]):.2f} | {v} |")
  out.append("")


PYTHIA_STEPS = {"step0": 0, "step1000": 1000, "step8000": 8000, "step36000": 36000, "step143000": 143000}


def pythia_ladder(rows, out: list[str]) -> None:
  out.append("## T3. Pretraining amount (E4, Pythia-410M checkpoints) and the Qwen3 low-lr control\n")
  out.append(
    "Pythia-410M (24 layers, d 1024, 16 heads, partial RoPE) fine-tuned from each pretraining checkpoint on A5 "
    "direct for ≤ 0.3B tokens, seed 0, at three lr. Pythia trains ≈ 2.1M tokens per step, so step 1000 ≈ 2B, "
    "8000 ≈ 17B, 36000 ≈ 75B, 143000 ≈ 300B pretraining tokens. Best lr per checkpoint = the highest k\\* "
    "(ties: the one that stopped on plateau, else the lower lr). Rule (experiments_plan.md E4): Spearman ρ ≤ −0.8 "
    "over the 5 checkpoints and k\\*(143000) ≤ ½ k\\*(step0) → pretraining amount lowers k\\*; k\\*(143000) within "
    "one grid step of k\\*(step0) → Qwen-specific; non-monotone → report the curve.\n"
  )
  py_all = sel(rows, family="p_pythia")
  py = sel(py_all, seed="0")
  lrs = sorted({r["lr"] for r in py}, key=float)
  out.append("| checkpoint | " + " | ".join(f"lr {lr}" for lr in lrs) + " | best |")
  out.append("|---|" + "---|" * (len(lrs) + 1))
  best = []
  for rev, step in sorted(PYTHIA_STEPS.items(), key=lambda kv: kv[1]):
    cells = [r for r in py if r["init"].endswith("@" + rev)]
    by = {r["lr"]: r for r in cells}

    def fmt(r):
      return (
        ("≥" if r["status"] != "estimate" else "")
        + str(r["k_star"])
        + ("" if r["status"] == "estimate" else f" ({r['stop_reason']})")
      )

    if cells:
      b = max(cells, key=lambda r: (r["k_star"], r["status"] == "estimate", -float(r["lr"])))
      best.append((step, b))
    out.append(
      f"| {rev} | "
      + " | ".join(fmt(by[lr]) if lr in by else "running" for lr in lrs)
      + f" | {fmt(b) if cells else ''} |"
    )
  if len(best) >= 3:
    rho = stats.spearmanr([s for s, _ in best], [b["k_star"] for _, b in best])
    k0 = next((b["k_star"] for s, b in best if s == 0), None)
    kend = next((b["k_star"] for s, b in best if s == 143000), None)
    out.append(
      f"\nBest-lr Spearman ρ(checkpoint, k\\*) = {rho.statistic:.2f} over {len(best)} checkpoints (rule: ≤ −0.8); "
      f"k\\*(step143000) = {kend}, ½ k\\*(step0) = {k0 / 2 if k0 else ''}. Both step0 and step1000 best cells are "
      "token-capped lower bounds; every checkpoint from step8000 on stopped on plateau.\n"
    )
  s1 = sel(py_all, seed="1")
  if s1:
    out.append("Seed 1 (best seed-0 lr per checkpoint; replicates, not used in ρ above):\n")
    out.append("| checkpoint | lr | seed 0 k\\* | seed 1 k\\* | seed 1 stop |\n|---|---|---|---|---|")
    for r in sorted(s1, key=lambda r: PYTHIA_STEPS[r["init"].split("@")[-1]]):
      rev = r["init"].split("@")[-1]
      r0 = sel(py, init=r["init"], lr=r["lr"])
      k0 = ("≥" if r0[0]["status"] != "estimate" else "") + str(r0[0]["k_star"]) if r0 else ""
      out.append(f"| {rev} | {r['lr']} | {k0} | {'≥' if r['status'] != 'estimate' else ''}{r['k_star']} | {r['stop_reason']} |")
    out.append("")
  out.append("Qwen3-0.6B-Base pretrained, A5 direct, seed 0, lr against the p_main cell at 3e-4:\n")
  out.append("| lr | k\\* | status | stop | tokens (B) |\n|---|---|---|---|---|")
  q = sel(rows, family="p_main", model="Qwen3-0.6B-Base", arm="direct", group="A5", seed="0") + sel(
    rows, family="p_lowlr"
  )
  for r in sorted(q, key=lambda r: -float(r["lr"])):
    out.append(f"| {r['lr']} | {r['k_star']} | {r['status']} | {r['stop_reason']} | {float(r['tokens']) / 1e9:.2f} |")
  out.append("")
  out.append("### Qwen3-0.6B A5 direct: k\\* against cumulative training tokens (continuation legs)\n")
  out.append("| seed | init | leg | k\\* | status | cumulative tokens (B) |\n|---|---|---|---|---|---|")
  legs = ["p_main", "p_cont", "p_cont2", "p_cont3", "p_cont4", "p_cont5"]
  for seed in ("0", "1"):
    for fam in legs:
      for r in sel(rows, family=fam, model="Qwen3-0.6B-Base", arm="direct", group="A5", seed=seed, lr="0.0003"):
        out.append(
          f"| {seed} | pretrained | {fam} | {r['k_star']} | {r['status']} | {float(r['cum_tokens'] or r['tokens']) / 1e9:.2f} |"
        )
    for r in sel(rows, family="p_rand", seed=seed):
      out.append(f"| {seed} | random | p_rand | {r['k_star']} | {r['status']} | {float(r['tokens']) / 1e9:.2f} |")
  out.append("")


# ---------------------------------------------------------------- figures


def fig_depth(rows, fits, path: Path) -> None:
  fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
  ax = axes[0]
  a5 = depth_rows(rows)
  scatter_runs(ax, a5, lambda r: r["L"], CAT[0], "A5 direct")
  summary(ax, a5, lambda r: r["L"], CAT[0])
  z60 = depth_rows(rows, group="Z60")
  scatter_runs(ax, z60, lambda r: r["L"] + 0.45, CAT[1], "Z60 direct (control)", marker="s")
  summary(ax, z60, lambda r: r["L"] + 0.45, CAT[1], half=0.15)
  cot = [
    r
    for r in sel(rows, group="A5", arm={"cot", "cot_echo"}, model="scratch", d=128, pos="rope")
    if r["family"] in {"b1_main", "b1_cot_uncensored"}
  ]
  scatter_runs(ax, cot, lambda r: r["L"] - 0.45, CAT[2], "A5 CoT / CoT-echo", marker="D")
  summary(ax, cot, lambda r: r["L"] - 0.45, CAT[2], half=0.15)
  ax.axhline(128, color=INK2, linewidth=0.8, linestyle=":")
  ax.text(24.3, 128, "cap 128", color=INK2, fontsize=8, va="center")
  log2_axis(ax)
  style(ax, "layers L", "k* (log₂ scale)", "k* against depth: A5 direct, Z60 direct, A5 CoT (d128, RoPE)")
  ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="lower right")
  ax = axes[1]
  for i, (g, name) in enumerate((
    ("S4", "S4 (solvable)"),
    ("A5", "A5 (non-solvable)"),
    ("PSL27", "PSL(2,7) (non-solvable)"),
  )):
    rs = depth_rows(rows, group=g)
    if g == "A5":
      rs = [r for r in rs if r["L"] in (2, 4, 8, 16)]
    scatter_runs(ax, rs, lambda r, i=i: r["L"] + (i - 1) * 0.5, CAT[i], name, marker="osD"[i])
    summary(ax, rs, lambda r, i=i: r["L"] + (i - 1) * 0.5, CAT[i], half=0.2)
  log2_axis(ax)
  style(ax, "layers L", "", "Group ladder: direct k* against depth (d128, RoPE)")
  ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
  fig.text(
    0.01,
    0.005,
    "Filled: plateau estimate. Open ▲: censored at cap or budget-stopped (lower bound). Horizontal tick: "
    "median over seeds; vertical bar: min–max. Points jittered horizontally. Fits: fits.md.",
    color=INK2,
    fontsize=8,
  )
  fig.tight_layout(rect=(0, 0.03, 1, 1))
  fig.savefig(path, dpi=160)
  plt.close(fig)


def fig_params(rs, fits, path: Path) -> None:
  fig, ax = plt.subplots(figsize=(7.5, 4.6))
  Ls = sorted({r["L"] for r in rs})
  cmap = {L: seq_color(i, len(Ls)) for i, L in enumerate(Ls)}
  for L in Ls:
    g = [r for r in rs if r["L"] == L]
    xs = np.array([r["params"] for r in g]) * np.exp(RNG.uniform(-0.04, 0.04, len(g)))
    for x, r in zip(xs, g):
      open_ = r["status"] != "estimate"
      ax.scatter(
        x,
        ystar(r),
        s=36,
        marker="^" if open_ else "o",
        facecolors=SURFACE if open_ else cmap[L],
        edgecolors=cmap[L],
        linewidths=1.3,
        zorder=3,
      )
    ax.scatter([], [], color=cmap[L], s=30, label=f"L{L}")
  ax.set_xscale("log")
  log2_axis(ax, (2, 4, 8, 16, 32, 64, 128, 256))
  ax.set_ylim(2.5, 300)
  style(ax, "parameters (log scale)", "k* (log₂ scale)", "A5 direct k* against parameter count, coloured by depth")
  ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, ncol=3, loc="lower right")
  fig.text(
    0.01,
    0.005,
    "From scratch, RoPE, untied (Tier X + M). Open ▲: censored / lower bound. Fits (AIC): fits.md.",
    color=INK2,
    fontsize=8,
  )
  fig.tight_layout(rect=(0, 0.03, 1, 1))
  fig.savefig(path, dpi=160)
  plt.close(fig)


def fig_curves(cfits, path: Path) -> None:
  fig, ax = plt.subplots(figsize=(7.5, 4.4))
  Ls = sorted(cfits)
  for i, L in enumerate(Ls):
    col = seq_color(i, len(Ls))
    shift = 2 ** ((i - (len(Ls) - 1) / 2) * 0.06)  # small per-depth offset on the log axis
    by_k = defaultdict(list)
    for r, _ in cfits[L]:
      for k, a in r["curve"].items():
        by_k[k].append(a)
    for k, accs in by_k.items():
      ax.scatter([k * shift] * len(accs), accs, s=14, color=col, alpha=0.75, linewidths=0, zorder=3)
      if len(accs) > 1:
        ax.vlines(k * shift, min(accs), max(accs), color=col, linewidth=1, alpha=0.4, zorder=2)
    ax.scatter([], [], s=14, color=col, label=f"L{L}")
  ax.set_xscale("log", base=2)
  ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
  ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
  ax.axhline(0.9, color=INK2, linewidth=0.8, linestyle=":")
  ax.text(1.05, 0.92, "0.9 (k* threshold)", color=INK2, fontsize=8)
  style(ax, "word length k (log₂ scale)", "accuracy", "A5 direct: accuracy against k by depth (RoPE, d128)")
  ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=3, loc="lower left")
  fig.text(
    0.01,
    0.005,
    "Dots: measured accuracy per seed (n = 512 per point); bars: min–max over seeds. Depths offset slightly "
    "in k for legibility. Per-run logistic fits: fits.md.",
    color=INK2,
    fontsize=8,
  )
  fig.tight_layout(rect=(0, 0.03, 1, 1))
  fig.savefig(path, dpi=160)
  plt.close(fig)


def fig_tier_p(rows, path: Path) -> None:
  fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
  ax = axes[0]
  series = [
    ("pretrained s0", "0", ["p_main", "p_cont", "p_cont2", "p_cont3", "p_cont4", "p_cont5"], CAT[0], "o"),
    ("pretrained s1", "1", ["p_main", "p_cont", "p_cont2", "p_cont3", "p_cont4", "p_cont5"], CAT[0], "D"),
    ("random init s0", "0", ["p_rand"], CAT[1], "o"),
    ("random init s1", "1", ["p_rand"], CAT[1], "D"),
  ]
  for label, seed, fams, col, mk in series:
    rs = [
      r
      for r in sel(rows, model="Qwen3-0.6B-Base", arm="direct", group="A5", seed=seed, lr="0.0003")
      if r["family"] in fams
    ]
    for r in rs:
      x = float(r["cum_tokens"] or r["tokens"]) / 1e9
      open_ = r["status"] != "estimate"
      ax.scatter(
        x, ystar(r), s=46, marker=mk, facecolors=SURFACE if open_ else col, edgecolors=col, linewidths=1.4, zorder=3
      )
    ax.scatter([], [], s=40, marker=mk, color=col, label=label)
  for r in sel(rows, family="p_lowlr"):
    ax.scatter(float(r["tokens"]) / 1e9, ystar(r), s=46, marker="s", color=CAT[2], zorder=3)
    ax.annotate(
      f"lr {r['lr']}",
      (float(r["tokens"]) / 1e9, ystar(r)),
      xytext=(5, -3),
      textcoords="offset points",
      fontsize=7,
      color=INK2,
    )
  ax.scatter([], [], s=40, marker="s", color=CAT[2], label="pretrained s0, low lr")
  ax.axhline(128, color=INK2, linewidth=0.8, linestyle=":")
  log2_axis(ax, (2, 4, 8, 16, 32, 64, 128))
  style(ax, "cumulative A5 training tokens (B)", "k* (log₂ scale)", "Qwen3-0.6B-Base, A5 direct: k* after each leg")
  ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="lower right")
  ax = axes[1]
  py = sel(rows, family="p_pythia", seed="0")
  revs = sorted(PYTHIA_STEPS, key=PYTHIA_STEPS.get)
  lrs = sorted({r["lr"] for r in py}, key=float)
  for j, lr in enumerate(lrs):
    for r in sel(py, lr=lr):
      rev = r["init"].split("@")[-1]
      x = revs.index(rev) + (j - 1) * 0.12
      open_ = r["status"] != "estimate"
      ax.scatter(
        x,
        ystar(r),
        s=46,
        marker="osD"[j],
        facecolors=SURFACE if open_ else CAT[j],
        edgecolors=CAT[j],
        linewidths=1.4,
        zorder=3,
      )
    ax.scatter([], [], s=40, marker="osD"[j], color=CAT[j], label=f"lr {lr}")
  ax.set_xticks(range(len(revs)))
  ax.set_xticklabels(["0\n(random)", "1k\n≈2B", "8k\n≈17B", "36k\n≈75B", "143k\n≈300B"], fontsize=8)
  log2_axis(ax, (4, 8, 16, 32, 64))
  style(ax, "Pythia-410M pretraining checkpoint (step, tokens)", "", "Pythia-410M, A5 direct, seed 0, ≤ 0.3B tokens")
  ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper right")
  fig.text(
    0.01,
    0.005,
    "Hollow: token-capped (lower bound) or censored at 128; filled: stopped on plateau. Left: each point is one leg; x is the "
    "cumulative A5 tokens including all earlier legs. Right: seed 0 only; seed 1 replicates in fits.md T3.",
    color=INK2,
    fontsize=8,
  )
  fig.tight_layout(rect=(0, 0.04, 1, 1))
  fig.savefig(path, dpi=160)
  plt.close(fig)


def fig_loops(rows, path: Path) -> None:
  loops = sel(rows, family="b1_loop")
  conds = sorted({(r["L"], r["n_unique"], r["loop_sample"]) for r in loops})
  fig, axes = plt.subplots(1, len(conds), figsize=(13, 3.6), sharey=True)
  for ax, (L, u, rr) in zip(axes, conds):
    untied = sel(rows, group="A5", arm="direct", model="scratch", pos="rope", d=128, n_unique=0, L=L, heads=2)
    untied = [r["k_star"] for r in untied if r["family"] in {"b1_main", "b1_size", "b1_depth"}]
    if untied:
      ax.axhspan(min(untied), max(untied), color=GRIDC, alpha=0.9, zorder=1)
      ax.text(0.52, max(untied) * 1.08, f"untied L{L}", color=INK2, fontsize=7)
    for r in sel(loops, L=L, n_unique=u, loop_sample=rr):
      ls = json.loads(r["loops_k_star"])
      xs = sorted(int(x) for x in ls)
      trained = L // u
      off = 2 ** ((int(r["seed"]) - 1) * 0.07)  # per-seed offset so coincident values stay visible
      ax.scatter(
        [x / trained * off for x in xs],
        [max(ls[str(x)], 0.75) for x in xs],
        color=CAT[int(r["seed"])],
        s=26,
        marker="osD"[int(r["seed"])],
        zorder=3,
        label=f"seed {r['seed']}",
      )
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2, 4])
    ax.set_xticklabels(["0.5×", "1×", "2×", "4×"])
    log2_axis(ax, (1, 2, 4, 8, 16, 32, 64))
    ax.set_ylim(0.6, 130)
    title = f"L{L}, {u} shared block{'s' if u > 1 else ''}{', random loops' if rr == 'True' else ''}"
    style(ax, "loops vs. trained", "k* (log₂ scale)" if ax is axes[0] else "", title)
  axes[0].legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left")
  fig.text(
    0.01,
    0.01,
    "Weight-shared loops (A5 direct, d128, RoPE): k* when the trained model is run at 0.5–4× its "
    "trained loop count. Grey band: k* range over seeds of untied models of the same effective depth. "
    "k* = 0 drawn at 0.75.",
    color=INK2,
    fontsize=8,
  )
  fig.tight_layout(rect=(0, 0.06, 1, 1))
  fig.savefig(path, dpi=160)
  plt.close(fig)


FORMAT_ARMS = ["direct", "direct 8k/4x", "fill_states", "copy", "cot", "cot_echo", "both:direct", "both:think_echo"]


def format_controls(rows, out: list[str]) -> None:
  out.append("## F11. Format controls: output length, state feedback, and the trace at inference (`b3_*`)\n")
  out.append(
    "A5 d128, 2 × 64 heads, fp32, cap 128, 16 384 tokens per step, seeds 0-2, all on one RTX 5090 pod (3 Dec). Formats: "
    "`methods.md` §1.4. `both` is one model trained on half direct, half trace (CoT-echo behind a FILL tag) tokens; its two "
    "rows are the same weights scored in each mode. `direct 8k/4x` trains on 8192 direct tokens per step at 4× patience, "
    "i.e. the direct half of `both` alone. 1×: `stage_patience` 6000 / `lr_drop_patience` 3000; 4×: 24000 / 12000. "
    "`≥`: k\\* at the cap. n = 512 per k (2,048-word re-scoring: `evals.md`).\n"
  )
  out.append("| L | pos | patience | arm | k\\* s0 / s1 / s2 | median | steps (k) | tokens (M) | stop |\n|---|---|---|---|---|---|---|---|---|")
  cells = defaultdict(list)
  for r in rows:
    if not r["family"].startswith("b3_"):
      continue
    arm = "direct 8k/4x" if r["family"] == "b3_direct8k" else r["arm"]
    pat = "4×" if r["family"].endswith("_p4") or r["family"] == "b3_direct8k" else "1×"
    cells[(-r["L"], r["pos"], pat, FORMAT_ARMS.index(arm))].append(r)
  for (nl, pos, pat, a), rs in sorted(cells.items()):
    rs = sorted(rs, key=lambda r: int(r["seed"]))
    out.append(
      f"| {-nl} | {pos} | {pat} | {FORMAT_ARMS[a]} | {ks_list(rs)} | {'≥' if np.median([r['k_star'] for r in rs]) >= 128 else ''}{np.median([r['k_star'] for r in rs]):g} | "
      + " / ".join(str(round(int(r["steps"]) / 1000)) for r in rs) + " | "
      + " / ".join(f"{float(r['tokens']) / 1e6:.0f}" for r in rs) + " | "
      + ", ".join(sorted({r["stop_reason"] for r in rs})) + " |"
    )
  out.append("\n**Fixed weights: trace mode over direct mode of the same `both` model.**\n")
  out.append("| L | patience | seed | direct mode | trace mode | ratio |\n|---|---|---|---|---|---|")
  for fam in ("b3_both", "b3_both_p4"):
    for L in (8, 4):
      for s in ("0", "1", "2"):
        d, t = sel(rows, family=fam, L=L, seed=s, arm="both:direct"), sel(rows, family=fam, L=L, seed=s, arm="both:think_echo")
        if d and t:
          ge = "≥" if t[0]["status"] != "estimate" else ""
          out.append(
            f"| {L} | {'4×' if fam.endswith('_p4') else '1×'} | {s} | {d[0]['k_star']} | {ge}{t[0]['k_star']} | "
            f"{ge}{t[0]['k_star'] / d[0]['k_star']:.1f} |"
          )
  out.append("")


P4_FAMILIES = {"b1_patience4", "b2_seeds_p4", "b3_formats_p4"}  # b1_shapes_p4 2x64 duplicates b1_patience4 seeds
P1_FAMILIES = PATIENCE_REF | {"b1_shapes", "b1_precision", "b2_seeds_p1", "b3_formats"}


def patience_same_platform(rows, out: list[str]) -> None:
  out.append("## F8. Patience compared within one platform, with training tokens\n")
  out.append(
    "F6 compares 1× and 4× cells that partly ran on different hardware (A5 L8 1× on the M4 Pro, 4× on the RTX PRO "
    "6000). The cross-platform replicate (T2) spans 2.7×, about 3 grid steps for one cell, so a patience effect is "
    "read here only within one platform and per seed. Direct, d128, 2 × 64 heads, MLP 4×, RoPE, fp32, cap 128. "
    "Tokens are training tokens per run (millions).\n"
  )
  out.append("| group | L | platform | seed | 1× k\\* (tokens M) | 4× k\\* (tokens M) | grid steps 4× − 1× |\n|---|---|---|---|---|---|---|")
  base = [
    r for r in rows
    if r["arm"] == "direct" and r["model"] == "scratch" and r["d"] == 128 and r["heads"] == 2 and r["head_dim"] == 64
    and r["pos"] == "rope" and r["precision"] == "fp32" and r["cap"] == 128 and r["n_unique"] == 0
    and r.get("d_ff_mult") in ("4", "")
  ]
  diffs = defaultdict(list)
  for g in ("A5", "S4", "PSL27"):
    for L in (8, 16, 24):
      cell = [r for r in base if r["group"] == g and r["L"] == L]
      for hw in sorted({r["hw"].rstrip("*") for r in cell}):
        for seed in sorted({r["seed"] for r in cell if r["hw"].rstrip("*") == hw}):
          r1 = [r for r in cell if r["hw"].rstrip("*") == hw and r["seed"] == seed and r["family"] in P1_FAMILIES]
          r4 = [r for r in cell if r["hw"].rstrip("*") == hw and r["seed"] == seed and r["family"] in P4_FAMILIES]
          if not (r1 and r4):
            continue
          a, b = r1[0], r4[0]
          st = grid_index(b["k_star"]) - grid_index(a["k_star"])
          diffs[(g, L)].append(st)
          ks = lambda r: ("≥" if r["status"] != "estimate" else "") + f"{r['k_star']} ({float(r['tokens'] or 0) / 1e6:.0f})"
          out.append(f"| {g} | {L} | {hw} | {seed} | {ks(a)} | {ks(b)} | {'≥' if b['status'] != 'estimate' else ''}{st:+d} |")
  out.append("\n| group | L | paired seeds | grid steps per seed |\n|---|---|---|---|")
  for (g, L), d in diffs.items():
    out.append(f"| {g} | {L} | {len(d)} | {', '.join(f'{x:+d}' for x in d)} |")
  out.append(
    "\nCells with no same-platform pair (S4 L8 seeds 0-2, S4 L16 and PSL(2,7): 1× on the RTX 4090, 4× on the RTX PRO 6000) "
    "are compared in F6 only, where a gap must exceed the ~3-grid-step platform spread to count. `b2_seeds_p1/p4` "
    "(seeds 3-6; A5 on the M1 Pro, S4 on the M4 Pro, both arms of a seed on the same machine) are the review-round "
    "pairs. `b3_formats` / `b3_formats_p4` direct (A5 L8, seeds 0-2, one RTX 5090 pod, 3 Dec) are the format-control baselines. A5 1× s3: the files hold two executions, probably two M1 workers in one directory (inferred from timings); the finished execution (plateau, k\\* 24) is "
    "used, the duplicate had periodic k\\* 48 at step 44k when last copied and did not finish, so this pair "
    "(+2) could be +0.\n"
  )


PROBE_DIRS = ("probe_e7", "probe_s4cot", "probe_e7_k2048", "probe_e7_k2048_cont")


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
  c = (p + z * z / (2 * n)) / (1 + z * z / n)
  h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
  return c - h, c + h


def holes_tolerant(runs_dir: Path, out: list[str]) -> None:
  out.append("## F9. Holes and horizons with sampling error (fine-k probes)\n")
  out.append(
    "The contiguous rule (k\\* = last k before the first accuracy < 0.9) reacts to one length. Here every probe dip "
    "(a length below 0.9 followed by a longer length ≥ 0.9) is classed by how far it sits below 0.9 in standard "
    "errors at n = 512 (z = (0.9 − acc) / √(0.9·0.1/512)); dips with z < 4 were re-scored on 4096 fresh words "
    "(`probe_retest`, seed 20261201). A hole is *confirmed* if z ≥ 4 or the re-test stays below 0.9.\n"
  )
  seen = {}
  for d in PROBE_DIRS:
    for f in sorted((runs_dir / d).glob("*.json")):
      j = json.loads(f.read_text())
      seen[j["run"]] = j
  retest = {}
  for f in (runs_dir / "probe_retest").glob("*/*.json"):
    j = json.loads(f.read_text())
    for k, a in j["acc"].items():
      retest[(Path(j["run"]).name, int(k))] = (a, j["n"])
  rows_out, per_group = [], defaultdict(lambda: [0, 0, 0])
  for run, j in seen.items():
    name = Path(run).name
    g, fmt = name.split("_")[0], j["fmt"]
    pos = "nope" if "_nope_" in name else "rope"
    a = {int(k): v for k, v in j["acc"].items()}
    conf, weak = [], []
    for h in j["holes"]:
      z = (0.9 - a[h]) / math.sqrt(0.09 / j["n"])
      rt = retest.get((name, h))
      if z >= 4 or (rt and rt[0] < 0.9):
        conf.append(h)
      else:
        weak.append(h)
      if z < 4:
        rows_out.append(
          f"| {name} | {h} | {a[h]:.3f} | {z:.1f} | {f'{rt[0]:.3f} (n {rt[1]})' if rt else 'not re-tested'} | "
          f"{'confirmed' if h in conf else 'not confirmed'} |"
        )
    key = (g, fmt, pos)
    per_group[key][0] += 1
    per_group[key][1] += bool(j["holes"])
    per_group[key][2] += bool(conf)
  out.append("| model | k | acc (n 512) | z | re-test | dip |\n|---|---|---|---|---|---|")
  out.extend(rows_out)
  out.append("\n| group | format | pos | models | with any dip | with a confirmed hole |\n|---|---|---|---|---|---|")
  for (g, fmt, pos), (n, any_, c) in sorted(per_group.items()):
    out.append(f"| {g} | {fmt} | {pos} | {n} | {any_} | {c} |")
  out.append(
    "\nZ60 has no dips under either encoding: its plain-CoT RoPE L4 failures are clean, permanent edges (first k "
    "below 0.9 at 17, 34, 43). Holes occur only under RoPE.\n"
  )


def length_filtered(runs_dir: Path, out: list[str]) -> None:
  out.append("## F10. Length extrapolation restricted to models that learned their trained length\n")
  out.append(
    "`bc6b_length` scores acc(f·K) / acc(K) with K the last curriculum length, whatever acc(K) is; a model that never "
    "learned K gives a ratio of noise (up to 2.4 in `b1_aspect`). Here only models with acc(K) ≥ 0.9 are kept, so "
    "the ratio measures extrapolation beyond a solved length.\n"
  )
  by = defaultdict(lambda: [0, []])
  for f in sorted((runs_dir / "bc6b_length").glob("*.json")):
    j = json.loads(f.read_text())
    K = str(j["K_train"])
    key = (j["group"], j["fmt"], j["pos"])
    by[key][0] += 1
    if j["acc"].get(K, 0) >= 0.9:
      r15 = [v for k, v in j["retention"].items() if abs(int(k) / int(K) - 1.5) < 0.1]
      if r15:
        by[key][1].append(r15[0])
  out.append("| group | format | pos | models | kept (acc(K) ≥ 0.9) | median retention at 1.5×K | max |\n|---|---|---|---|---|---|---|")
  tot = kept = 0
  for (g, fmt, pos), (n, rs) in sorted(by.items()):
    tot += n
    kept += len(rs)
    med = f"{np.median(rs):.2f}" if rs else ""
    mx = f"{max(rs):.2f}" if rs else ""
    out.append(f"| {g} | {fmt} | {pos} | {n} | {len(rs)} | {med} | {mx} |")
  out.append(f"\n{kept} of {tot} models learned their trained length.\n")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--table", type=Path, default=Path("research_notes/strand_b_results"))
  ap.add_argument("--runs", type=Path, default=Path("runs/strand_b"))
  args = ap.parse_args()
  rows = load(args.table)
  figs = args.table / "figures"
  figs.mkdir(exist_ok=True)
  out = [
    "# Strand B: fits and summary statistics\n",
    "Generated by `python -m ttc_reasoning.strand_b.eval.analysis` from `runs_master.csv`. Methods and definitions "
    "are in `methods.md`. Figures are in `figures/`.\n",
  ]
  dfits = depth_law(rows, out)
  width_effect(rows, out)
  prs, pfits = params_vs_depth(rows, out)
  cfits = curve_fits(rows, out)
  heads_vs_width(rows, out)
  heads_p4(rows, out)
  patience_check(rows, out)
  depth_form(rows, out)
  patience_same_platform(rows, out)
  format_controls(rows, out)
  holes_tolerant(args.runs, out)
  length_filtered(args.runs, out)
  pythia_ladder(rows, out)
  replication_note(rows, out)
  medians_table(rows, out)
  (args.table / "fits.md").write_text("\n".join(out) + "\n")
  fig_depth(rows, dfits, figs / "fig1_depth_and_ladder.png")
  fig_params(prs, pfits, figs / "fig2_params_vs_kstar.png")
  fig_curves(cfits, figs / "fig3_accuracy_vs_k.png")
  fig_tier_p(rows, figs / "fig4_tier_p.png")
  fig_loops(rows, figs / "fig5_loops.png")
  print(f"wrote {args.table / 'fits.md'} and {len(list(figs.glob('*.png')))} figures")


if __name__ == "__main__":
  main()
