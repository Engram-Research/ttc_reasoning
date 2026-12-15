"""Paper figures v4 (improved typography, spacing, and visual hierarchy), read from runs_master.csv and eval JSONs.
No result is typed in here.

  uv run python research_notes/strand_b_results/figures/paper_figures_v4.py

Writes paper_figures_v4/*.{pdf,png} next to this file and prints the counts behind each panel.
"""

import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import matplotlib # ty:ignore

matplotlib.use("Agg")
import matplotlib.pyplot as plt # ty:ignore
import numpy as np # ty:ignore
from matplotlib.lines import Line2D # ty:ignore
from matplotlib.patches import Patch # ty:ignore
from matplotlib.ticker import FixedLocator, NullLocator # ty:ignore

from ttc_reasoning.strand_b.eval.analysis import P1_FAMILIES, P4_FAMILIES, design, interval, interval_fit, load

logging.getLogger("fontTools").setLevel(logging.ERROR)
HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "runs" / "strand_b"
OUT = HERE / "paper_figures_v4"
OUT.mkdir(exist_ok=True)
ROWS = load(HERE.parent)

plt.rcParams.update({
  "font.family": "serif",
  "font.serif": ["Times New Roman", "DejaVu Serif"],
  "mathtext.fontset": "cm",
  "font.size": 8.5,
  "axes.titlesize": 9.2,
  "axes.titleweight": "bold",
  "axes.titlepad": 6.0,
  "axes.labelsize": 8.5,
  "xtick.labelsize": 7.6,
  "ytick.labelsize": 7.6,
  "legend.fontsize": 7.2,
  "legend.frameon": False,
  "axes.spines.top": False,
  "axes.spines.right": False,
  "axes.linewidth": 0.75,
  "axes.grid": True,
  "axes.axisbelow": True,
  "grid.alpha": 0.22,
  "grid.linewidth": 0.5,
  "grid.color": "#888888",
  "savefig.dpi": 300,
  "savefig.bbox": "tight",
  "savefig.pad_inches": 0.04,
  "pdf.fonttype": 42,
})

# Okabe-Ito palette; consistent group identity across every figure
BLUE, SKY, ORANGE, GREEN, PURPLE, YELLOW, VERMIL = (
  "#0072B2",
  "#56B4E9",
  "#D55E00",
  "#009E73",
  "#CC79A7",
  "#E69F00",
  "#B2453A",
)
INK, GREY, LIGHT_BG = "#1A1A1A", "#6E6E6E", "#F4F5F7"

GROUPS = {
  "Z60": (YELLOW, "v", r"$\mathbb{Z}_{60}$"),
  "S4": (GREEN, "s", r"$S_4$"),
  "A5": (BLUE, "o", r"$A_5$"),
  "S5": (PURPLE, "P", r"$S_5$"),
  "PSL27": (ORANGE, "D", r"$\mathrm{PSL}(2,7)$"),
}
ORDER = {"A5": 60, "Z60": 60, "S4": 24, "PSL27": 168, "S5": 120}
P4_ALL = P4_FAMILIES | {"b2_d64_heads", "b3_d64_heads", "b1_depth_form", "b3_both_p4"}


# --------------------------------------------------------------------------- helpers
def sel(rows=ROWS, **kw):
  return [
    r for r in rows if all((r[k] in v) if isinstance(v, (set, tuple, list)) else r[k] == v for k, v in kw.items())
  ]


def jload(d):
  return [(f.stem, json.loads(f.read_text())) for f in sorted((RUNS / d).glob("*.json"))]


def noise_ratio():
  kw = dict(group="A5", arm="direct", L=8, d=128, pos="rope", precision="fp32", heads=2, head_dim=64)
  a, b = ({r["seed"]: r["k_star"] for r in sel(family=f, **kw)} for f in ("b1_main", "b1_precision"))
  return max(max(a[s], b[s]) / min(a[s], b[s]) for s in a.keys() & b.keys())


NOISE = noise_ratio()


def k_axis(ax, lo, hi, axis="y", step=1, custom_ticks=None):
  t = custom_ticks if custom_ticks is not None else [2**i for i in range(0, 12, step) if lo <= 2**i <= hi]
  (ax.set_yscale if axis == "y" else ax.set_xscale)("log", base=2)
  a = ax.yaxis if axis == "y" else ax.xaxis
  a.set_major_locator(FixedLocator(t))
  a.set_minor_locator(NullLocator())
  a.set_ticklabels([str(v) for v in t])
  (ax.set_ylim if axis == "y" else ax.set_xlim)(lo, hi)


def cap_line(ax, y_cap, label=None, ha="right", x=None):
  ax.axhline(y_cap, color=GREY, ls=":", lw=0.85, alpha=0.75, zorder=1)
  if label:
    tr = ax.get_yaxis_transform()
    xp = (0.015 if ha == "left" else 0.985) if x is None else x
    ax.text(xp, y_cap * 1.05, label, fontsize=6.4, color=GREY, ha=ha, va="bottom", transform=tr)


def noise_bar(ax, x, y, label=True):
  """x in axes fraction, y the lower end in data units."""
  tr = ax.get_yaxis_transform()
  ax.plot([x, x], [y, y * NOISE], color="#999999", lw=2.4, solid_capstyle="butt", transform=tr, zorder=2)
  if label:
    ax.text(
      x + 0.018,
      y * math.sqrt(NOISE),
      f"{NOISE:.1f}$\\times$\nnoise",
      fontsize=6.2,
      color=GREY,
      va="center",
      linespacing=0.95,
      transform=tr,
    )


def bound(r):
  return r["status"] != "estimate"


def mark(ax, x, k, is_bound, color, marker="o", s=18, alpha=0.82, hollow=False, arrow_pt=7.5):
  """Censored -> crisp upward triangle + compact arrow; otherwise hollow or filled marker."""
  if is_bound:
    ax.scatter(
      [x],
      [k],
      marker="^",
      s=s * 1.25,
      facecolors="white" if hollow else color,
      edgecolors=color,
      linewidths=0.95,
      zorder=5,
    )
    ax.annotate(
      "",
      xy=(x, k),
      xytext=(0, arrow_pt),
      textcoords="offset points",
      zorder=4,
      arrowprops=dict(arrowstyle="<-", color=color, lw=0.85, shrinkA=0, shrinkB=2.0),
    )
  elif hollow:
    ax.scatter([x], [k], marker=marker, s=s, facecolors="white", edgecolors=color, linewidths=0.95, zorder=4)
  else:
    ax.scatter([x], [k], marker=marker, s=s, color=color, alpha=alpha, edgecolors="white", linewidths=0.25, zorder=4)


def dots(ax, x, rows, color, marker="o", width=0.35, s=18, alpha=0.82, med=0.0, hollow=False, log_x=False):
  """Plot runs at x with controlled spread (multiplicative if log_x=True) and optional median bar."""
  if not rows:
    return
  rows = sorted(rows, key=lambda r: (r["seed"], r["family"]))
  off = np.linspace(-width / 2, width / 2, len(rows)) if len(rows) > 1 else [0.0]
  for o, r in zip(off, rows):
    xp = x * (2**o) if log_x else x + o
    mark(ax, xp, r["k_star"], bound(r), color, marker, s, alpha, hollow)
  if med:
    xm_lo, xm_hi = (x * (2**-med), x * (2**med)) if log_x else (x - med, x + med)
    ax.plot([xm_lo, xm_hi], [median(rows)] * 2, color=INK, lw=1.6, solid_capstyle="round", zorder=6)


def strip_bands(ax, n_cats, start=0):
  """Subtle alternating vertical background bands for categorical multi-series panels."""
  for i in range(start, n_cats, 2):
    ax.axvspan(i - 0.5, i + 0.5, color=LIGHT_BG, zorder=0, lw=0)


def median(rows):
  return float(np.median([r["k_star"] for r in rows]))


def handle(color, marker, label, ls="", open_=False, lw=1.4, ms=4.8):
  return Line2D(
    [],
    [],
    color=color,
    marker=marker or None,
    ls=ls,
    label=label,
    ms=ms,
    lw=lw,
    markerfacecolor="white" if open_ else color,
    markeredgecolor=color,
    markeredgewidth=0.95,
  )


BOUND = handle(GREY, "^", "lower bound (cap / budget)", open_=True)
MED = Line2D([], [], color=INK, lw=1.6, label="median")
P1H = handle(GREY, "o", r"$1\times$ patience", open_=True)
P4H = handle(GREY, "o", r"$4\times$ patience")


def fig_legend(fig, handles, ncol=4, y=-0.02):
  fig.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.5, y),
    ncol=ncol,
    columnspacing=1.2,
    handletextpad=0.45,
    borderaxespad=0.0,
  )


def save(fig, name, note=""):
  fig.savefig(OUT / f"{name}.pdf")
  fig.savefig(OUT / f"{name}.png")
  plt.close(fig)
  print(f"[{name}] {note}")


def scratch_direct(**kw):
  base = dict(
    arm="direct",
    model="scratch",
    pos="rope",
    precision="fp32",
    n_unique=0,
    lr="0.001",
    d=128,
    heads=2,
    head_dim=64,
    d_ff_mult=("4", ""),
  )
  return sel(**{**base, **kw})


def probes(pattern, *dirs):
  out = {}
  for d in dirs:
    for f in sorted((RUNS / d).glob(pattern)):
      out[f.stem] = json.loads(f.read_text())
  return out


def fixed_point():
  fam = defaultdict(list)
  for name, r in jload("fixed_point"):
    T = r["trained_loops"]
    k = max([int(k) for k, v in r["by_k"].items() if v["acc"][T - 1] >= 0.9], default=2)
    fam["rr" in name].append((name, T, r["by_k"][str(k)]))
  return fam


# --------------------------------------------------------------------------- 1: depth
def loop_kind(r):
  if r["family"] == "b3_loop":
    n = r["name"]
    return "variant", ("le+rs" if "_le_rs" in n else "le" if "_le_" in n else "rs")
  return ("random" if r["loop_sample"] == "True" else "fixed"), ""


def fig1():
  fig = plt.figure(figsize=(8.6, 3.25))
  gs = fig.add_gridspec(2, 3, width_ratios=[1.60, 1.12, 0.93], hspace=0.16, wspace=0.30)
  a, b = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
  acc, norm = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])

  p1 = scratch_direct(group="A5", family=P1_FAMILIES, cap=128)
  p4 = scratch_direct(group="A5", family=P4_FAMILIES, cap=128)
  e3 = scratch_direct(group="A5", family="b1_depth_form")

  # Keep LINEAR L so log-linear M&S is straight and empirical depth scaling is visibly CONCAVE in L
  for rows, dx, col, mk, hollow in (
    (p1, -0.45, SKY, "o", True),
    (p4, 0.00, GREEN, "D", False),
    (e3, +0.45, ORANGE, "s", False),
  ):
    for L in sorted({r["L"] for r in rows}):
      dots(a, L + dx, sel(rows, L=L), col, mk, width=0.36, s=16, hollow=hollow, log_x=False)

  for rows, dx, col, ls in ((p1, -0.45, SKY, "--"), (e3, +0.45, ORANGE, "-")):
    Ls = sorted({r["L"] for r in rows})
    a.plot([L + dx for L in Ls], [median(sel(rows, L=L)) for L in Ls], ls, color=col, lw=1.6, zorder=3)

  loops = [
    r for r in sel(group="A5", arm="direct", family=("b1_loop", "b3_loop"), d=128, pos="rope") if r["n_unique"] > 0
  ]
  lstyle = {"fixed": (PURPLE, "X", +0.90), "random": (PURPLE, "P", +1.30), "variant": (VERMIL, "x", +1.70)}
  for kind, (col, mk, dx) in lstyle.items():
    rows = [r for r in loops if loop_kind(r)[0] == kind]
    for L in sorted({r["L"] for r in rows}):
      dots(a, L + dx, sel(rows, L=L), col, mk, width=0.28, s=18, alpha=0.88, log_x=False)

  lo, hi = map(np.array, zip(*(interval(r) for r in e3)))
  grid = np.linspace(8, 32, 120)
  aics = {}
  for name, cols, ls in (
    ("power law", [lambda r: math.log2(r["L"])], "--"),
    ("hinge at 16", [lambda r: min(r["L"], 16), lambda r: max(r["L"] - 16, 0)], "-."),
  ):
    th, nll = interval_fit(design(e3, cols), lo, hi)
    aics[name] = 2 * nll + 2 * len(th)
    a.plot(grid, 2 ** (design([{"L": g} for g in grid], cols) @ th[:-1]), ls, color=INK, lw=1.05, zorder=2)

  ms = np.linspace(4, 30, 60)
  a.plot(ms, 2 ** ((ms + 15.8) / 4.8), ":", color=GREY, lw=1.0, zorder=2)
  cap_line(a, 128, "cap 128")

  a.set_xlim(0.5, 34.8)
  a.set_xticks([2, 4, 8, 12, 16, 20, 24, 32])
  a.set_xticklabels(["2", "4", "8", "12", "16", "20", "24", "32"], fontsize=7.2)
  k_axis(a, 2.8, 850)
  a.set(
    xlabel="Depth $L$ (unrolled for tied loops)", ylabel="Horizon $k^*$", title=r"(a) $A_5$ direct scaling ($d=128$)"
  )
  noise_bar(a, 0.035, 150)

  a.legend(
    handles=[
      Line2D([], [], color=INK, lw=1.05, ls="--", label="power law"),
      Line2D([], [], color=INK, lw=1.05, ls="-.", label="hinge L=16"),
      Line2D([], [], color=GREY, lw=1.25, ls=":", label="M&S 2025 (dense)"),
    ],
    loc="upper left",
    bbox_to_anchor=(0.11, 0.99),
    fontsize=6.4,
    frameon=True,
    framealpha=0.88,
    facecolor="white",
    edgecolor="none",
  )

  # (b) Cliffs
  ramp = {8: SKY, 16: "#3B8BC2", 24: "#165388", 32: "#08264A"}
  for r in sorted(e3, key=lambda r: (r["L"], r["seed"])):
    ks = sorted(r["curve"])
    b.plot(ks, [r["curve"][k] for k in ks], "-", marker="s", markersize="1.5", color=ramp[r["L"]], lw=1.2, alpha=0.88)
  b.axhline(0.9, color=GREY, ls=":", lw=0.85)
  b.text(1.2, 0.92, "90%", fontsize=6.5, color=GREY)
  k_axis(b, 1, 540, axis="x", custom_ticks=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
  b.tick_params(axis="x", labelsize=6.9)
  for lbl in b.get_xticklabels():
    if lbl.get_text() in ("128", "512"):
      lbl.set_rotation(25)
  b.set(
    xlabel="Word length $k$",
    ylabel="Accuracy",
    ylim=(-0.03, 1.05),
    title=r"(b) Horizon cliffs ($4\times$, cap 512)",
  )
  b.legend(
    handles=[handle(c, "", f"$L={L}$", "-", lw=1.5) for L, c in ramp.items()],
    loc="lower left",
    fontsize=7.0,
    frameon=True,
    framealpha=0.9,
    facecolor="white",
    edgecolor="none",
  )

  # (c) Tied loops past T
  fam, mult = fixed_point(), [1, 2, 4, 8]
  for rr, col in ((False, PURPLE), (True, GREEN)):
    for _, T, v in fam[rr]:
      x = np.arange(T, 8 * T + 1)
      acc.plot(x / T, [v["acc"][i - 1] for i in x], color=col, lw=0.55, alpha=0.32)
      norm.plot(x / T, [v["norm"][i - 1] for i in x], color=col, lw=0.55, alpha=0.32)
    for ax, key in ((acc, "acc"), (norm, "norm")):
      ax.plot(
        mult,
        [np.median([v[key][m * T - 1] for _, T, v in fam[rr]]) for m in mult],
        "-o",
        color=col,
        lw=1.0,
        ms=1.5,
        label=("random $r$" if rr else "fixed $T$") + f" ({len(fam[rr])})",
      )
  for ax in (acc, norm):
    ax.set_xscale("log", base=2)
    ax.set_xticks(mult, [f"${m}T$" for m in mult])
    ax.xaxis.set_minor_locator(NullLocator())
  acc.set_xticklabels([])
  acc.set(ylim=(-0.04, 1.06), ylabel="Accuracy", title="(c) Loops past $T$")
  norm.set(yscale="log", ylabel=r"$\|h\|/\sqrt{d}$", xlabel="Unrolled iterations")
  norm.legend(
    loc="upper left", fontsize=6.4, handlelength=1.2, frameon=True, framealpha=0.85, facecolor="white", edgecolor="none"
  )

  fig_legend(
    fig,
    [
      handle(SKY, "o", r"untied $1\times$ (cap 128)", ls="--", open_=True),
      handle(GREEN, "D", r"untied $4\times$ (cap 128)"),
      handle(ORANGE, "s", r"untied $4\times$ (cap 512)", ls="-"),
      BOUND,
      handle(PURPLE, "X", "tied loop (fixed $T$)"),
      handle(PURPLE, "P", "tied loop (random $r$)"),
      handle(VERMIL, "x", "tied loop (emb. / res. scale)"),
    ],
    ncol=4,
    y=-0.03,
  )
  save(fig, "fig1_depth", f"untied {len(p1)}+{len(p4)}+{len(e3)}, tied {len(loops)}; AIC {aics}")


# --------------------------------------------------------------------------- 2: groups and width
def state_geometry(name, k="2"):
  """Representation test of a b3_dsweep model (eval/state_geometry.py): (equivariance R^2, shuffled R^2)."""
  f = RUNS / "state_geometry" / f"b3_dsweep__{name}.json"
  if not f.exists():
    return None
  rep = json.loads(f.read_text())["by_k"][k]["by_layer"][-1].get("rep")
  return (rep["equiv_r2"], rep["equiv_r2_shuf"]) if rep else None


def fig2():
  fig = plt.figure(figsize=(8.6, 3.9))
  gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.1, 1.45], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.10)
  a, b, c = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[:, 2])
  b2 = fig.add_subplot(gs[1, 1], sharex=b)

  # (a) Group ladder: 1x lighter dashed/hollow in background, 4x bold solid/filled in foreground
  fams1 = {"Z60": {"b1_main"}, "A5": P1_FAMILIES, "S4": P1_FAMILIES, "PSL27": P1_FAMILIES, "S5": {"b1_opsize"}}
  Ls, counts = (2, 4, 8, 16), {}
  strip_bands(a, len(Ls))
  for i, (g, (col, mk, _)) in enumerate(GROUPS.items()):
    for p4, fam in ((False, fams1[g]), (True, P4_FAMILIES)):
      rows = [r for r in scratch_direct(group=g, family=fam, cap=128) if r["L"] in Ls]
      counts[g, "4x" if p4 else "1x"] = len(rows)
      xs = [x for x, L in enumerate(Ls) if sel(rows, L=L)]
      if not xs:
        continue
      dx = (i - 2) * 0.14 + (0.035 if p4 else -0.035)
      for x in xs:
        dots(
          a,
          x + dx,
          sel(rows, L=Ls[x]),
          col,
          mk,
          width=0.04,
          s=13 if p4 else 11,
          alpha=0.9 if p4 else 0.55,
          hollow=not p4,
        )
      a.plot(
        [x + dx for x in xs],
        [median(sel(rows, L=Ls[x])) for x in xs],
        "-" if p4 else "--",
        color=col,
        lw=1.5 if p4 else 1.0,
        alpha=0.95 if p4 else 0.65,
      )
  cap_line(a, 128, "cap 128", ha="left", x=0.11)
  k_axis(a, 1.5, 250)
  a.set_xticks(range(len(Ls)), [str(L) for L in Ls])
  a.set_xlim(-0.5, len(Ls) - 0.5)
  a.set(xlabel="Depth $L$", ylabel="Horizon $k^*$", title=r"(a) Group ladder ($d=128$)")
  noise_bar(a, 0.04, 28)

  # (b) Width sweep: cleaner log2 ticks (drop 24 & 96 label crowding, keep minor ticks at 24, 48, 96)
  sweep = sel(family="b3_dsweep")
  wlog = {}
  for g in ("S4", "A5", "S5", "PSL27"):
    col, mk, _ = GROUPS[g]
    for ff, ls, alt in (("4", "-", False), ("64", ":", True)):
      rows = sel(sweep, group=g, d_ff_mult=ff)
      if not rows:
        continue
      ds = sorted({r["d"] for r in rows})
      for d in ds:
        dots(
          b,
          d * (1.035 if alt else 1.0),
          sel(rows, d=d),
          col,
          "x" if alt else mk,
          width=0.05,
          s=15 if alt else 14,
          alpha=0.88,
          log_x=True,
        )
      b.plot([d * (1.035 if alt else 1.0) for d in ds], [median(sel(rows, d=d)) for d in ds], ls, color=col, lw=1.45)
      wlog[g, ff] = [(d, sorted(r["k_star"] for r in sel(rows, d=d))) for d in ds]
      # bottom: linear-equivariance R^2 of the state code (same runs, same seed jitter), shuffled baseline faint
      eq_med, sh_med = [], []
      for d in ds:
        runs = sorted(sel(rows, d=d), key=lambda r: (r["seed"], r["family"]))
        vals = [(r, state_geometry(r["name"])) for r in runs]
        vals = [(r, v) for r, v in vals if v]
        off = np.linspace(-0.025, 0.025, len(vals)) if len(vals) > 1 else [0.0]
        xd = d * (1.035 if alt else 1.0)
        for o, (_, (eq, _sh)) in zip(off, vals):
          b2.scatter(
            [xd * 2**o],
            [eq],
            marker="x" if alt else mk,
            s=15 if alt else 14,
            color=col,
            alpha=0.88,
            edgecolors="white" if not alt else None,
            linewidths=0.25 if not alt else 0.9,
            zorder=4,
          )
        eq_med.append(float(np.median([v[0] for _, v in vals])))
        sh_med.append(float(np.median([v[1] for _, v in vals])))
      xs = [d * (1.035 if alt else 1.0) for d in ds]
      b2.plot(xs, eq_med, ls, color=col, lw=1.45)
      b2.plot(xs, sh_med, ls, color=col, lw=0.8, alpha=0.4)
      wlog[g, ff, "equiv"] = [(d, round(e, 2), round(s, 2)) for d, e, s in zip(ds, eq_med, sh_med)]
  b.set_xscale("log", base=2)
  b.xaxis.set_major_locator(FixedLocator([16, 24, 32, 48, 64, 96, 128]))
  b.xaxis.set_minor_locator(NullLocator())
  k_axis(b, 0.85, 240)
  b.set(ylabel=r"Horizon $k^*$", title="(b) Residual-stream width sweep")
  b.tick_params(labelbottom=False)
  b2.set_xticks([16, 24, 32, 48, 64, 96, 128], ["16", "24", "32", "48", "64", "96", "128"], fontsize=7.0)
  b2.xaxis.set_minor_locator(NullLocator())
  b2.set_ylim(0, 1.04)
  b2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
  b2.set(xlabel=r"Width $d$ ($L=8$, $1\times$ patience)", ylabel=r"Equivariance $R^2$")

  # (c) Sub-layers at d = 64: alternating category bands + clean 2-line x-labels
  cells = [
    ("1×64\n4d", 1, "4", False),
    ("2×32\n4d", 2, "4", False),
    ("2×32\n16d", 2, "16", False),
    ("2×32\n4d", 2, "4", True),
    ("4×16\n4d", 4, "4", True),
    ("8×8\n4d", 8, "4", True),
  ]
  strip_bands(c, len(cells))
  base = sel(
    group=("S4", "A5", "S5", "PSL27"),
    arm="direct",
    model="scratch",
    pos="rope",
    precision="fp32",
    n_unique=0,
    L=8,
    d=64,
    cap=128,
  )
  for x, (_, h, ff, p4) in enumerate(cells):
    for i, g in enumerate(("S4", "A5", "S5", "PSL27")):
      rows = [
        r for r in sel(base, group=g, heads=h, d_ff_mult=(ff, "") if ff == "4" else ff) if (r["family"] in P4_ALL) == p4
      ]
      col, mk, _ = GROUPS[g]
      xc = x + (i - 1.5) * 0.19
      dots(c, xc, rows, col, mk, width=0.10, med=0.075, s=13, hollow=not p4)
  c.axvline(2.5, color=INK, lw=0.75, ls="--", alpha=0.6)
  for x, t in ((1.0, r"$1\times$ patience"), (4.0, r"$4\times$ patience")):
    c.text(x, 185, t, ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK)
  k_axis(c, 1.5, 240)
  c.set_xticks(range(len(cells)), [t[0] for t in cells], fontsize=7.0)
  c.set_xlim(-0.5, len(cells) - 0.5)
  c.set(xlabel=r"Heads $\times$ head dim & MLP width ($d=64, L=8$)", title=r"(c) Sub-layer capacity ($d=64$)")

  # Single unified legend across the entire figure (eliminates triple group-legend clutter)
  fig_legend(
    fig,
    [handle(col, mk, lab, "-") for col, mk, lab in GROUPS.values()]
    + [
      handle(GREEN, "x", r"$S_4$, MLP $64d$", ":"),
      Line2D(
        [],
        [],
        color=GREY,
        ls="--",
        lw=1.1,
        marker="o",
        mfc="white",
        mec=GREY,
        ms=4.5,
        label=r"$1\times$ patience (hollow)",
      ),
      Line2D(
        [], [], color=GREY, ls="-", lw=1.5, marker="o", mfc=GREY, mec=GREY, ms=4.5, label=r"$4\times$ patience (filled)"
      ),
      Line2D([], [], color=GREY, ls="-", lw=0.8, alpha=0.4, label=r"(b) shuffled-label $R^2$"),
      MED,
      BOUND,
    ],
    ncol=5,
    y=-0.04,
  )
  save(fig, "fig2_groups_width", f"ladder {counts}; sweep keys {list(wlog.keys())}")


# --------------------------------------------------------------------------- 3: what makes CoT work
def fig3():
  fig = plt.figure(figsize=(8.6, 3.25))
  gs = fig.add_gridspec(1, 4, width_ratios=[1.75, 0.78, 0.85, 0.85], wspace=0.30)
  a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
  cz, ca = fig.add_subplot(gs[2]), fig.add_subplot(gs[3])

  A8 = dict(group="A5", L=8, d=128, pos="rope")
  arms = [
    ("Direct", sel(family="b3_formats", arm="direct", **A8), sel(family="b3_formats_p4", arm="direct", **A8)),
    (
      "Fill-states",
      sel(family="b3_formats", arm="fill_states", **A8),
      sel(family="b3_formats_p4", arm="fill_states", **A8),
    ),
    ("Copy", sel(family="b3_formats", arm="copy", **A8), sel(family="b3_formats_p4", arm="copy", **A8)),
    ("D-int (geom.)", sel(family="b1_dint", arm=("dint(cot)", "dint(cot_echo)"), **A8), []),
    ("D-int (lin.)", sel(family="b1_dint_controls", arm=("dint(cot)", "dint(cot_echo)"), **A8), []),
    ("Both: direct", sel(family="b3_both", arm="both:direct", **A8), sel(family="b3_both_p4", arm="both:direct", **A8)),
    (
      "Both: trace",
      sel(family="b3_both", arm="both:think_echo", **A8),
      sel(family="b3_both_p4", arm="both:think_echo", **A8),
    ),
    ("CoT", sel(family="b3_formats", arm="cot", **A8), []),
    ("CoT-echo", sel(family="b3_formats", arm="cot_echo", **A8), []),
  ]
  strip_bands(a, len(arms))
  for x, (_, r1, r4) in enumerate(arms):
    col = ORANGE if x >= 6 else BLUE if x in (0, 5) else GREY
    dx1 = -0.16 if r4 else 0.0
    dots(a, x + dx1, r1, col, "o", width=0.14, med=0.11, s=15, hollow=True)
    if r4:
      dots(a, x + 0.16, r4, col, "o", width=0.14, med=0.11, s=15, hollow=False)
  cap_line(a, 128)
  k_axis(a, 2, 210)
  a.set_xlim(-0.55, len(arms) - 0.45)
  a.set_xticks(range(len(arms)), [t[0] for t in arms], fontsize=7.0, rotation=32, ha="right", rotation_mode="anchor")
  a.set(ylabel="Horizon $k^*$", title=r"(a) Format ablations ($A_5, L=8$)")
  noise_bar(a, 0.025, 38)

  # (b) Dual-mode models at identical weights
  sets = [
    ("b3_both", 4, BLUE, r"$L=4, 1\times$"),
    ("b3_both", 8, SKY, r"$L=8, 1\times$"),
    ("b3_both_p4", 8, ORANGE, r"$L=8, 4\times$"),
  ]
  for i, (fam, L, col, _) in enumerate(sets):
    rows = sel(family=fam, group="A5", L=L)
    for s in sorted({r["seed"] for r in rows}):
      d, t = sel(rows, seed=s, arm="both:direct")[0], sel(rows, seed=s, arm="both:think_echo")[0]
      dx = (i - 1) * 0.065 + (int(s) - 1) * 0.022
      b.plot([dx, 1 + dx], [d["k_star"], t["k_star"]], "-", color=col, lw=1.15, alpha=0.85)
      mark(b, dx, d["k_star"], bound(d), col, "o", 16, 0.9)
      mark(b, 1 + dx, t["k_star"], bound(t), col, "o", 16, 0.9)
  cap_line(b, 128, ha="left")
  k_axis(b, 2, 210)
  b.set_xticks([0, 1], ["Direct\nmode", "Trace\nmode"])
  b.set(xlim=(-0.32, 1.32), title="(b) Same weights")
  b.legend(
    handles=[handle(col, "o", lab, "-") for _, _, col, lab in sets],
    loc="lower right",
    fontsize=6.6,
    frameon=True,
    framealpha=0.88,
    facecolor="white",
    edgecolor="none",
  )

  # (c) Z60 vs A5 crossover: use categorical index for L in {2, 4, 6, 8} so markers at cap=128 separate cleanly
  forms = [
    ("direct", "rope", BLUE, "-", "Direct RoPE"),
    ("cot", "rope", ORANGE, "-", "CoT RoPE"),
    ("cot", "nope", PURPLE, "--", "CoT NoPE"),
    ("cot_echo", "rope", GREEN, "-.", "Echo RoPE"),
  ]
  L_vals = [2, 4, 6, 8]
  for ax, g in ((cz, "Z60"), (ca, "A5")):
    strip_bands(ax, len(L_vals))
    for i, (arm, pos, col, ls, _) in enumerate(forms):
      rows = sel(family="b1_main", group=g, arm=arm, pos=pos, d=128)
      xs = [idx for idx, L in enumerate(L_vals) if sel(rows, L=L)]
      dx = (i - 1.5) * 0.18
      for idx in xs:
        dots(ax, idx + dx, sel(rows, L=L_vals[idx]), col, GROUPS[g][1], width=0.08, s=11, alpha=0.75)
      ax.plot([idx + dx for idx in xs], [median(sel(rows, L=L_vals[idx])) for idx in xs], ls, color=col, lw=1.45)
    cap_line(ax, 128, ha="left")
    k_axis(ax, 2, 210)
    ax.set_xticks(range(len(L_vals)), [str(L) for L in L_vals])
    ax.set_xlim(-0.5, len(L_vals) - 0.5)
    ax.set(xlabel="Depth $L$", title=f"(c) {GROUPS[g][2]}" if g == "Z60" else f"(d) {GROUPS[g][2]}")
  ca.set_yticklabels([])

  fig_legend(
    fig,
    [P1H, P4H, MED, BOUND] + [handle(col, "", lab, ls, lw=1.6) for _, _, col, ls, lab in forms],
    ncol=4,
    y=-0.06,
  )
  save(fig, "fig3_cot", "format ablations, dual-mode, and Z60/A5 crossover")


# --------------------------------------------------------------------------- 4: Markov execution and OOD
def fig4():
  fig = plt.figure(figsize=(8.6, 5.2))
  gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.52, wspace=0.24, width_ratios=[1.08, 1.0])
  a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

  cols = defaultdict(list)
  iv = jload("bc5_interventions")
  for _, r in iv:
    ok = lambda row, k: k.startswith("clean_j") and row[k]["acc"] >= 0.9
    cf = [
      row["corrupt_" + k[6:]]["follow"] for row in r["rows"] for k in row if ok(row, k) and "corrupt_" + k[6:] in row
    ]
    fr = [
      row["foreign_retention_" + k[6:]]
      for row in r["rows"]
      for k in row
      if ok(row, k) and "foreign_retention_" + k[6:] in row
    ]
    gap = [abs(row["acc"] - row["p_pow_k"]) for row in r["rows"] if row.get("p_pow_k") is not None]
    pr = r.get("probe") or {}
    for key, val in (
      ("follow", np.mean(cf) if cf else None),
      ("foreign", np.mean(fr) if fr else None),
      ("markov", 1 - float(np.median(gap)) if gap else None),
      ("answer", max(pr["answer"]) if pr.get("answer") else None),
      ("s1", pr["s1"][-1] if pr.get("s1") else None),
    ):
      if val is not None:
        cols[key].append(val)

  names = [
    ("follow", "Follows\ncorrupt state", BLUE),
    ("foreign", "Foreign-prefix\nretention", ORANGE),
    ("markov", r"$1-|\mathrm{acc}-p^k|$", PURPLE),
    ("answer", "Answer probe\nat SEP", GREY),
    ("s1", "$s_1$ probe\n(control)", GREEN),
  ]
  strip_bands(a, len(names))
  for x, (key, _, col) in enumerate(names):
    v = np.array(cols[key])
    off = 0.52 * ((np.arange(len(v)) * 0.618034) % 1 - 0.5)
    a.scatter(x + off, v, s=9, color=col, alpha=0.50, linewidths=0)
    a.plot([x - 0.30, x + 0.30], [np.median(v)] * 2, color=INK, lw=1.8, solid_capstyle="round")
  a.set_xticks(range(len(names)), [n[1] for n in names], fontsize=7.1)
  a.set_xlim(-0.5, len(names) - 0.5)
  a.set(ylim=(-0.05, 1.06), ylabel="Rate or probe accuracy", title=f"(a) Causal trace use ({len(iv)} CoT models)")

  ret, kept, total = defaultdict(list), 0, 0
  for _, r in jload("bc6b_length"):
    K = r["K_train"]
    total += 1
    if r["acc"].get(str(K), 0) < 0.9:
      continue
    v = [x for k, x in r["retention"].items() if abs(int(k) / K - 1.5) < 0.1]
    if v:
      kept += 1
      ret[r["group"], "direct" if r["fmt"] in ("direct", "filler") else "cot", r["pos"]].append(v[0])
  grp = [g for g in GROUPS if any(k[0] == g for k in ret)]
  forms = [
    ("direct", "rope", SKY, "o", "Direct/filler RoPE"),
    ("direct", "nope", BLUE, "D", "Direct/filler NoPE"),
    ("cot", "rope", ORANGE, "s", "CoT/echo RoPE"),
    ("cot", "nope", YELLOW, "v", "CoT/echo NoPE"),
  ]
  strip_bands(b, len(grp))
  for x, gname in enumerate(grp):
    b.plot([x - 0.42, x + 0.42], [1 / ORDER[gname]] * 2, color=GREY, ls=":", lw=1.15)
    for i, (f, pos, col, mk, _) in enumerate(forms):
      v = ret.get((gname, f, pos), [])
      if v:
        xc = x + (i - 1.5) * 0.20
        b.scatter(
          xc + 0.11 * ((np.arange(len(v)) * 0.618034) % 1 - 0.5),
          v,
          s=12,
          color=col,
          marker=mk,
          alpha=0.65,
          linewidths=0,
        )
        b.plot([xc - 0.08, xc + 0.08], [np.median(v)] * 2, color=INK, lw=1.5)
  b.set_xticks(range(len(grp)), [GROUPS[g][2] for g in grp])
  b.set_xlim(-0.5, len(grp) - 0.5)
  b.set(
    ylim=(-0.04, 1.06),
    ylabel=r"$\mathrm{acc}(1.5K)\,/\,\mathrm{acc}(K)$",
    title=f"(b) Length extrapolation at $1.5K$ ({kept} solved)",
  )
  b.legend(
    handles=[handle(col, mk, lab) for _, _, col, mk, lab in forms]
    + [Line2D([], [], color=GREY, ls=":", lw=1.2, label="chance")],
    loc="upper right",
    fontsize=6.6,
    frameon=True,
    framealpha=0.9,
    facecolor="white",
    edgecolor="none",
  )

  # (c) Compositional OOD splits with explicit k*=0 floor band and single median ID reference bar per sub-column
  runs = defaultdict(list)
  for fam in ("bc6a_strategy", "bc6a_t4_patience4"):
    for f in sorted((RUNS / fam).glob("*/final.json")):
      n = f.parent.name
      if n[:2] == "T4" and "_nope_" in n:
        continue
      runs[fam, n[:2]].append((n[3:].split("_L")[0], "_ctl" in n, json.loads(f.read_text())["k_star"]))
  spec = [
    ("bc6a_strategy", "T3", "n3", "Held-out pairs"),
    ("bc6a_strategy", "T3", "n4", "Backward query"),
    ("bc6a_t4_patience4", "T4", "n3", "Held-out pairs"),
    ("bc6a_t4_patience4", "T4", "n4", "Backward query"),
  ]
  y = lambda k: max(k, 0.5)
  strip_bands(c, len(spec))
  c.axhspan(0.38, 0.72, color="#FDECEC", alpha=0.55, zorder=0, lw=0)
  c.axhline(0.72, color="#C88888", ls="--", lw=0.65, zorder=1)

  for x, (fam, task, key, _) in enumerate(spec):
    for i, fmt in enumerate(("direct", "cot", "cot_echo")):
      rs = [r for r in runs[fam, task] if r[0] == fmt]
      mk, xc = ("o", "s", "D")[i], x + (i - 1) * 0.27
      zs = [r[2][key] for r in rs if not r[1]]
      id_vals = [r[2]["n1"] for r in rs if not r[1]]
      if id_vals:
        c.plot([xc - 0.105, xc + 0.105], [y(float(np.median(id_vals)))] * 2, color=GREY, lw=2.0, alpha=0.85, zorder=2)
      c.scatter(
        xc + np.linspace(-0.08, 0.08, len(zs)),
        [y(k) for k in zs],
        s=18,
        marker=mk,
        color=BLUE,
        alpha=0.72,
        edgecolors="white",
        linewidths=0.25,
        zorder=4,
      )
      for r in rs:
        if r[1]:
          c.scatter(
            [xc], [y(r[2][key])], s=34, marker=mk, facecolors="none", edgecolors=ORANGE, linewidths=1.35, zorder=5
          )

  k_axis(c, 0.38, 68)
  c.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8, 16, 32]))
  c.set_yticklabels(["0", "1", "2", "4", "8", "16", "32"])
  c.axvline(1.5, color=INK, lw=0.8, ls="--", alpha=0.6)
  for x, t in ((0.5, "Multi-hop relations ($1\\times$ patience)"), (2.5, r"In-context FSM (RoPE, $4\times$ patience)")):
    c.text(x, 49, t, ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK)
  c.set_xticks(range(len(spec)), [s[3] for s in spec])
  c.set_xlim(-0.5, len(spec) - 0.5)
  c.set_ylabel("$k^*$ on novel split")
  c.set_title("(c) Compositional OOD splits: zero-shot vs. 5% exposure control")

  fig_legend(
    fig,
    [
      handle(BLUE, "o", "Direct"),
      handle(BLUE, "s", "CoT"),
      handle(BLUE, "D", "CoT-echo"),
      handle(ORANGE, "o", "5% backward-query training control", open_=True, ms=5.5),
      Line2D([], [], color=GREY, lw=2.0, label="in-distribution median $k^*$"),
    ],
    ncol=5,
    y=-0.01,
  )
  save(fig, "fig4_markov_ood", f"trace {len(iv)} models; length {kept}/{total} solved")


# --------------------------------------------------------------------------- 5: pretraining
def eff_layers(v):
  r = np.array(v["ratio"][1:])
  return r.sum() ** 2 / (r**2).sum()


def fig5():
  fig = plt.figure(figsize=(8.6, 3.25))
  gs = fig.add_gridspec(2, 2, height_ratios=[2.25, 1.0], hspace=0.18, wspace=0.25, width_ratios=[1.08, 1.0])
  a, b, g = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

  q = [
    r
    for r in sel(model="Qwen3-0.6B-Base", group="A5", arm="direct")
    if r["family"].startswith(("p_main", "p_cont", "p_rand", "p_lowlr"))
  ]
  tok = lambda r: float(r["cum_tokens"]) / 1e9
  seed_col = {"0": ORANGE, "1": BLUE}

  # Pair random-init and pretrained by seed colour: hollow diamond = random init, filled trajectory = pretrained
  for s in ("0", "1"):
    legs = sorted((r for r in q if r["init"] == "pretrained" and r["seed"] == s and r["family"] != "p_lowlr"), key=tok)
    a.plot([tok(r) for r in legs], [r["k_star"] for r in legs], "-", color=seed_col[s], lw=1.5, zorder=3)
    for r in legs:
      mark(a, tok(r), r["k_star"], bound(r), seed_col[s], "s" if s == "0" else "o", s=24, alpha=0.92)
    for r in sel(q, init="random", seed=s):
      mark(a, tok(r), r["k_star"], bound(r), seed_col[s], "D", s=30, hollow=True)
      # Draw horizontal callout between matched random-init and pretrained completion at k*=128
      if s == "1" and legs and legs[-1]["k_star"] == r["k_star"]:
        t_rand, t_pre = tok(r), tok(legs[-1])
        a.annotate(
          "",
          xy=(t_pre - 0.03, r["k_star"]),
          xytext=(t_rand + 0.03, r["k_star"]),
          arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1, ls="--"),
          zorder=2,
        )
        a.text(
          0.5 * (t_rand + t_pre),
          r["k_star"] * 1.16,
          f"{t_pre / t_rand:.1f}$\\times$ tokens",
          ha="center",
          va="bottom",
          fontsize=6.8,
          color=BLUE,
          fontweight="bold",
        )

  for r in sel(q, family="p_lowlr"):
    mark(a, tok(r), r["k_star"], bound(r), PURPLE, "X", s=26, alpha=0.95)

  cap_line(a, 128, "cap 128")
  k_axis(a, 2, 240)
  a.set(
    xlabel="Cumulative fine-tuning tokens (billions)",
    ylabel="Horizon $k^*$",
    xlim=(0, 1.66),
    title="(a) Qwen3-0.6B: Pre-trained vs. matched scratch",
  )
  noise_bar(a, 0.05, 24)
  a.legend(
    handles=[
      handle(ORANGE, "D", "Seed 0: random init", open_=True),
      handle(ORANGE, "s", "Seed 0: pre-trained (36T)", "-"),
      handle(BLUE, "D", "Seed 1: random init", open_=True),
      handle(BLUE, "o", "Seed 1: pre-trained (36T)", "-"),
      handle(PURPLE, "X", r"Pre-trained, low LR ($\leq 3\cdot 10^{-5}$)"),
      BOUND,
    ],
    loc="lower right",
    fontsize=6.5,
    ncol=1,
    frameon=True,
    framealpha=0.9,
    facecolor="white",
    edgecolor="none",
  )

  steps = [0, 1000, 8000, 36000, 143000]
  p = sel(family="p_pythia")
  best, geo = [], dict(jload("layer_geometry"))
  strip_bands(b, len(steps))
  strip_bands(g, len(steps))
  for x, st in enumerate(steps):
    cell = [r for r in p if r["init"].endswith(f"@step{st}")]
    s0 = sorted(sel(cell, seed="0"), key=lambda r: float(r["lr"]))
    top = max(s0, key=lambda r: (r["k_star"], r["stop_reason"] == "plateau", -float(r["lr"])))
    for o, r in zip((-0.17, 0.0, +0.17), s0):
      if r is top:
        best.append((x + o, r["k_star"]))
      mark(b, x + o, r["k_star"], bound(r), BLUE, "o", s=22 if r is top else 12, alpha=0.95 if r is top else 0.35)
    for r in sel(cell, seed="1"):
      mark(b, x + 0.30, r["k_star"], bound(r), ORANGE, "s", s=20, alpha=0.92)
    v = next(v for n, v in geo.items() if f"@step{st}_" in n and v["base"])
    le = eff_layers(v["by_k"]["8"])
    g.plot([x], [le], "o", color=INK, ms=4.8, zorder=3)

  b.plot(*zip(*best), "-", color=BLUE, lw=1.4, alpha=0.85, zorder=3)
  k_axis(b, 6, 72)
  noise_bar(b, 0.86, 22)
  b.set(ylabel="Horizon $k^*$", title="(b) Pythia-410M checkpoints ($A_5$ direct)", xlim=(-0.5, 4.5))
  b.set_xticks(range(5), [])
  b.legend(
    handles=[
      handle(BLUE, "o", "Seed 0 (3 LRs; line = best)", "-"),
      handle(ORANGE, "s", "Seed 1 (best LR)"),
    ],
    loc="lower left",
    fontsize=6.5,
    frameon=True,
    framealpha=0.88,
    facecolor="white",
    edgecolor="none",
  )

  L = len(next(v for n, v in geo.items() if "pythia" in n)["by_k"]["8"]["ratio"]) - 1
  g.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([15, 20, L]))
  g.axhline(L, color=GREY, ls=":", lw=0.85, alpha=0.75, zorder=1)
  g.set(
    ylim=(13.5, 24.5),
    xlim=(-0.5, 4.5),
    ylabel=f"Base $L_{{\\mathrm{{eff}}}}$\n(of {L})",
    xlabel="Pre-training checkpoint (tokens)",
  )
  g.set_xticks(range(5), [f"{s // 1000}k\n({s * 2.097e6 / 1e9:.0f}B)" if s else "0\n(0B)" for s in steps])
  save(fig, "fig5_pretraining", f"{len(q)} Qwen runs, {len(p)} Pythia runs")


# --------------------------------------------------------------------------- appendix
def figA1():
  fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True, gridspec_kw={"wspace": 0.16})
  pairs = defaultdict(list)
  base = scratch_direct(group=("A5", "S4", "PSL27"), cap=128)
  for r4 in sel(base, family=P4_FAMILIES):
    key = lambda r: (r["group"], r["L"], r["seed"], r["hw"].rstrip("*"))
    r1 = [r for r in base if r["family"] in P1_FAMILIES and key(r) == key(r4)]
    if r1:
      pairs[r4["group"], r4["L"]].append((r1[0], r4))
  hw = sorted({p[1]["hw"].rstrip("*") for v in pairs.values() for p in v})
  cm = dict(zip(hw, (BLUE, ORANGE, GREEN, PURPLE)))
  for ax, ((g, L), ps) in zip(axes, sorted(pairs.items())):
    cap_line(ax, 128, "cap 128" if L == 16 else None)
    for i, (p, q) in enumerate(sorted(ps, key=lambda t: t[1]["seed"])):
      col, dx = cm[q["hw"].rstrip("*")], (i - (len(ps) - 1) / 2) * 0.032
      ax.plot([dx, 1 + dx], [p["k_star"], q["k_star"]], "-", color=col, lw=1.1, alpha=0.78)
      for x, r in ((dx, p), (1 + dx, q)):
        mark(ax, x, r["k_star"], bound(r), col, "o", s=18, alpha=0.92)
    ax.set_xticks([0, 1], [r"$1\times$ patience", r"$4\times$ patience"])
    ax.set(xlim=(-0.32, 1.32), title=f"{GROUPS[g][2]}, $L={L}$ ({len(ps)} pairs)")
    k_axis(ax, 4, 240)
  noise_bar(axes[1], 0.08, 6)
  axes[0].set_ylabel("Horizon $k^*$")
  fig_legend(fig, [handle(cm[h], "o", h, "-") for h in hw] + [BOUND], ncol=5, y=-0.02)
  save(fig, "figA1_patience_pairs", f"{sum(len(v) for v in pairs.values())} same-machine pairs")


def figA2():
  fig, (b, c) = plt.subplots(1, 2, figsize=(7.6, 2.85), gridspec_kw={"width_ratios": [1.65, 1.0], "wspace": 0.28})
  s4 = probes("S4_cot_L8_d128_rope_k128_s*.json", "probe_e7", "probe_s4cot")
  echo = probes("S4_cot_echo_L8_d128_rope_k128_s*.json", "probe_e7")
  nope = probes("A5_cot_L8_d128_nope_k128_s*.json", "probe_e7")

  for (name, r), (col, mk, lw) in zip(
    sorted(s4.items()), ((YELLOW, "", 1.15), (ORANGE, "o", 1.45), (PURPLE, "", 1.15))
  ):
    b.plot(
      [int(k) for k in r["acc"]], list(r["acc"].values()), "-", marker=mk or None, color=col, lw=lw, ms=2.8, zorder=3
    )
  # Draw flat 1.00 controls cleanly on top with distinct dashing so they aren't buried
  for runs_d, col, ls in ((echo, GREEN, "-"), (nope, BLUE, "--")):
    for r in runs_d.values():
      b.plot([int(k) for k in r["acc"]], list(r["acc"].values()), ls, color=col, lw=1.25, alpha=0.9, zorder=4)

  b.axhline(0.9, color=GREY, ls=":", lw=0.85)
  k_axis(b, 0.95, 135, axis="x")
  b.set(
    xlabel="Word length $k$",
    ylabel="Accuracy",
    ylim=(-0.03, 1.06),
    title="(a) RoPE length holes ($L=8$)",
  )
  b.legend(
    handles=[
      handle(YELLOW, "", "$S_4$ CoT RoPE, s0", "-"),
      handle(ORANGE, "o", "$S_4$ CoT RoPE, s1", "-"),
      handle(PURPLE, "", "$S_4$ CoT RoPE, s2", "-"),
      handle(GREEN, "", "$S_4$ CoT-echo RoPE (3 seeds)", "-"),
      handle(BLUE, "", "$A_5$ CoT NoPE (3 seeds)", "--"),
    ],
    loc="lower left",
    fontsize=6.6,
    frameon=True,
    framealpha=0.9,
    facecolor="white",
    edgecolor="none",
  )

  q = json.loads((RUNS / "probe_quartiles" / "S4_cot_L8_d128_rope_k128_s1.json").read_text())["by_k"]
  for (k, r), (col, mk) in zip(q.items(), ((ORANGE, "o"), (GREY, "X"), (BLUE, "s"), (PURPLE, "D"))):
    c.plot(range(1, 5), r["quartiles"], "-", marker=mk, color=col, lw=1.45, ms=4.5, label=f"$k={k}$")
  c.set_xticks(range(1, 5), ["Q1", "Q2", "Q3", "Q4"])
  c.set_xlim(0.8, 4.2)
  c.set(
    ylim=(-0.03, 1.06),
    xlabel="Chain quartile",
    ylabel="Teacher-forced step accuracy",
    title="(b) Step breakdown ($S_4$ CoT RoPE, s1)",
  )
  c.legend(loc="lower left", ncol=2, fontsize=6.8, frameon=True, framealpha=0.9, facecolor="white", edgecolor="none")
  save(fig, "figA2_rope_holes", f"S4 {len(s4)}, echo {len(echo)}, NoPE {len(nope)}")


def figA3():
  fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.85), gridspec_kw={"wspace": 0.30})
  fam = fixed_point()
  mult = [1, 2, 4, 8]
  for rr, col in ((False, PURPLE), (True, GREEN)):
    for _, T, v in fam[rr]:
      x = np.arange(T, 8 * T + 1)
      turn = np.maximum(np.array([v["turn"][i - 2] for i in x]), 1e-6)  # clamp fp32 cos floor cleanly at 1e-6
      norm = np.array([v["norm"][i - 1] for i in x])
      a.plot(x / T, turn, color=col, lw=0.65, alpha=0.35)
      b.plot(norm, turn, "-", color=col, lw=0.65, alpha=0.35)
      b.scatter([norm[0]], [turn[0]], s=16, color=col, marker="o", zorder=4)
      b.scatter([norm[-1]], [turn[-1]], s=22, color=col, marker="X", zorder=5)
    # Bold median turn curve across loop multipliers
    med_turn = [max(float(np.median([v["turn"][m * T - 2] for _, T, v in fam[rr]])), 1e-6) for m in mult]
    a.plot(mult, med_turn, "-o", color=col, lw=1.8, ms=4.0, zorder=5)

  a.set_xscale("log", base=2)
  a.set_xticks(mult, [f"${m}T$" for m in mult])
  a.xaxis.set_minor_locator(NullLocator())
  a.set(
    yscale="log",
    ylim=(7e-7, 1.5),
    xlabel="Unrolled loop iterations",
    ylabel=r"Angular turn $1-\cos(h_{t-1}, h_t)$",
    title="(a) Angular freezing across loops",
  )
  b.set(
    xscale="log",
    yscale="log",
    ylim=(7e-7, 1.5),
    xlabel=r"Normalised hidden norm $\|h_t\|/\sqrt{d}$",
    title=r"(b) Phase portrait: turn vs. norm ($1T \to 8T$)",
  )

  fig_legend(
    fig,
    [
      handle(PURPLE, "o", f"Fixed loop count ({len(fam[False])} runs; bold = median)", "-"),
      handle(GREEN, "o", f"Random loop count ({len(fam[True])} runs; bold = median)", "-"),
      handle(GREY, "o", "State at $1T$"),
      handle(GREY, "X", "State at $8T$"),
    ],
    ncol=4,
    y=-0.04,
  )
  save(fig, "figA3_loop_dynamics", "loop angular turn vs hidden-state norm")


def figA4():
  fig, axes = plt.subplots(1, 4, figsize=(8.2, 2.35), sharey=True, gridspec_kw={"wspace": 0.14})
  titles = {
    "Qwen3-0.6B-Base_pretrained": "Qwen3-0.6B (pretrained)",
    "Qwen3-0.6B-Base_random": "Qwen3-0.6B (random init)",
    "Llama-3.2-1B_pretrained": "Llama-3.2-1B (pretrained)",
    "L12_d640": "Scratch ($L=12, d=640$)",
  }
  confirm = jload("p_stitch_confirm")
  order = [next((n, r) for n, r in confirm if key in n) for key in titles]
  for i, (ax, (_, r), title) in enumerate(zip(axes, order, titles.values())):
    ax.axhspan(0.90, 1.05, color="#EAF4EC", alpha=0.45, zorder=0, lw=0)
    for w in r:
      ks = [int(k) for k in w["acc"]]
      base = w["x"] is None
      ax.plot(
        np.array(ks) / ks[0],
        list(w["acc"].values()),
        "--o" if base else "-",
        color=INK if base else BLUE,
        lw=1.45 if base else 1.15,
        ms=3.5,
        alpha=1.0 if base else 0.72,
        zorder=4 if base else 3,
      )
    ax.axhline(0.9, color=GREEN, ls=":", lw=0.95)
    ax.set(ylim=(-0.03, 1.05), title=title)
    ax.title.set_fontsize(8.2)
    ax.set_xticks([1, 1.25, 1.5, 1.75, 2], ["1.0", "1.25", "1.5", "1.75", "2.0"])
  axes[0].set_ylabel("Accuracy")
  fig.supxlabel(r"Relative length $k \,/\, k^*_{\mathrm{unmodified}}$", fontsize=8.5, y=-0.02)
  fig_legend(
    fig,
    [
      handle(INK, "o", "Unmodified baseline", "--"),
      handle(BLUE, "", "Repeated block window (top 3 screened windows)", "-"),
      Line2D([], [], color=GREEN, ls=":", lw=1.0, label="90% horizon threshold"),
    ],
    ncol=3,
    y=-0.12,
  )
  save(fig, "figA4_stitching", f"{len(confirm)} confirmed models (n=1024)")


def figA5():
  fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.15), gridspec_kw={"width_ratios": [1.0, 1.75], "wspace": 0.25})
  grids = [("bc6c_t6", "Original grid", GREY), ("b3_t6_short", r"Rerun (25% short $S_7$ words)", BLUE)]
  fmts = [
    ("direct", "rope"),
    ("direct", "nope"),
    ("cot", "rope"),
    ("cot", "nope"),
    ("cot_echo", "rope"),
    ("cot_echo", "nope"),
  ]
  runs = {}
  for fam, _, _ in grids:
    for f in sorted((RUNS / fam).glob("*/final.json")):
      n = f.parent.name
      fmt = n[3:].split("_L")[0]
      pos = "nope" if "_nope_" in n else "rope"
      r = json.loads(f.read_text())
      acc = r["acc"] if isinstance(r["acc"], dict) else json.loads(r["acc"].replace("'", '"').replace("None", "null"))
      runs[fam, n] = dict(
        fmt=fmt,
        pos=pos,
        ctl="_ctl" in n,
        pilot1=fam == "b3_t6_short" and "_min" not in n,
        k=r["k_star"],
        acc1={g: acc[g]["1"] for g in ("A5", "PSL27") if g in acc},
      )

  strip_bands(a, 2)
  for gi, (fam, _, col) in enumerate(grids):
    rs = [v for (f, _), v in runs.items() if f == fam]
    for xi, g in enumerate(("A5", "PSL27")):
      v = [r["acc1"][g] for r in rs]  # ty:ignore
      x = xi + (gi - 0.5) * 0.34
      a.scatter(x + 0.18 * ((np.arange(len(v)) * 0.618034) % 1 - 0.5), v, s=14, color=col, alpha=0.72, linewidths=0)
      a.plot([x - 0.12, x + 0.12], [np.median(v)] * 2, color=INK, lw=1.6)
  a.axhline(0.99, color=ORANGE, ls=":", lw=1.1)
  a.text(1.46, 0.965, "$\\geq 0.99$ check line", ha="right", va="top", fontsize=6.6, color=ORANGE)
  a.set_xticks([0, 1], [r"$A_5$", r"$\mathrm{PSL}(2,7)$"])
  a.set(
    ylim=(-0.03, 1.06),
    xlim=(-0.55, 1.55),
    ylabel="Single-step accuracy ($k=1$)",
    title="(a) Single-step generator check",
  )

  y = lambda k: max(k, 0.5)  # noqa: E731
  strip_bands(b, len(fmts))
  b.axhspan(0.38, 0.72, color="#FDECEC", alpha=0.55, zorder=0, lw=0)
  b.axhline(0.72, color="#C88888", ls="--", lw=0.65, zorder=1)
  for xi, (fmt, pos) in enumerate(fmts):
    for gi, (fam, _, col) in enumerate(grids):
      for ti, (g, mk) in enumerate((("A5", "o"), ("PSL27", "D"))):
        rs = [v for (f, _), v in runs.items() if f == fam and v["fmt"] == fmt and v["pos"] == pos]
        x = xi + (gi - 0.5) * 0.38 + (ti - 0.5) * 0.15
        z = [r for r in rs if not r["ctl"] and not r["pilot1"]]
        if z:
          b.scatter(
            np.full(len(z), x) + np.linspace(-0.035, 0.035, len(z)),
            [y(r["k"][g]) for r in z],  # ty:ignore
            s=16,
            marker=mk,
            color=col,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.25,
            zorder=4,
          )
        for r in rs:
          if r["ctl"]:
            b.scatter(
              [x],
              [y(r["k"][g])],  # ty:ignore
              s=36,
              marker=mk,
              facecolors="none",
              edgecolors=ORANGE,
              linewidths=1.3,
              zorder=5,
            )
          if r["pilot1"]:
            b.scatter(
              [x],
              [y(r["k"][g])],  # ty:ignore
              s=36,
              marker=mk,
              facecolors="none",
              edgecolors=PURPLE,
              linewidths=1.3,
              zorder=5,
            )

  k_axis(b, 0.38, 46)
  b.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8, 16, 32]))
  b.set_yticklabels(["0", "1", "2", "4", "8", "16", "32"])
  b.set_xticks(
    range(len(fmts)),
    [
      f"{'Echo' if f == 'cot_echo' else f.replace('cot', 'CoT').replace('direct', 'Direct')}\n{p.replace('rope', 'RoPE').replace('nope', 'NoPE')}"
      for f, p in fmts
    ],
  )
  b.set_xlim(-0.55, len(fmts) - 0.45)
  b.set(
    ylabel="$k^*$ (on held-out subgroup)",
    title=r"(b) Zero-shot subgroup transfer ($A_5, \mathrm{PSL}(2,7) \subset S_7$)",
  )

  fig_legend(
    fig,
    [
      handle(GREY, "o", "Original grid"),
      handle(BLUE, "o", r"Rerun (25% short $S_7$ words)"),
      handle(INK, "o", r"Test: $A_5$", open_=True),
      handle(INK, "D", r"Test: $\mathrm{PSL}(2,7)$", open_=True),
      handle(ORANGE, "o", r"Control: 1% $A_5$ in training", open_=True, ms=5.5),
      handle(PURPLE, "o", "Pilot 1 (10% short words, 9k steps)", open_=True, ms=5.5),
    ],
    ncol=3,
    y=-0.04,
  )
  save(fig, "figA5_s7_transfer", f"{len(runs)} S7 transfer runs")


if __name__ == "__main__":
  for f in (fig1, fig2, fig3, fig4, fig5, figA1, figA2, figA3, figA4, figA5):
    f()
