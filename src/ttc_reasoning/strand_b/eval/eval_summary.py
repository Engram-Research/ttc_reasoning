"""Summary of the eval-only outputs and the B-C6 training runs, written to evals.md next to the master table.

Reads, under runs/strand_b:
  probe_e7*/          E7 fine-k probes (eval/probe.py): first k below 0.9 and holes, per CoT model
  bc5_interventions/  B-C5 (eval/interventions.py): corrupt / foreign / shuffle, answer probe at SEP, acc vs p^k
  bc6b_length/        B-C6b (eval/length_extrap.py): accuracy beyond the longest trained length
  format_infer/       b3 format controls and b1_main baselines re-scored at n = 2048 (eval/format_infer.py)
  fixed_point/        loop fixed-point probe (eval/fixed_point.py)
  bc6*/ final.json    B-C6a/c training runs (train/extrap_trainer.py): k* per novelty split

Nothing is filtered: every file found is in a per-model table; the summary rows aggregate them.

  python -m ttc_reasoning.strand_b.eval.eval_summary --out research_notes/strand_b_results
"""

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from ttc_reasoning.common.paths import RUNS_DIR


def md_table(headers, rows) -> str:
  lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
  lines += ["| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in rows]
  return "\n".join(lines)


def med(xs) -> str:
  xs = [x for x in xs if x is not None]
  return f"{st.median(xs):.2f}" if xs else ""


def probes(root: Path) -> list[str]:
  out = ["## E7: fine-k probes of CoT models (`eval/probe.py`)\n"]
  out.append(
    "Accuracy at every k on a geometric grid (×1.12), n = 512 per k, same words for every run of a group. "
    "edge = some k below 0.9 and no later k back above it; hole = a k below 0.9 followed by a k ≥ 0.9.\n"
  )
  for d in sorted(p for p in root.glob("probe_e7*") if p.is_dir()):
    rows, agg = [], defaultdict(lambda: [0, 0, 0])
    for f in sorted(d.glob("*.json")):
      r = json.loads(f.read_text())
      acc = {int(k): v for k, v in r["acc"].items()}
      name = f.stem
      parts = name.split("_")
      pos = "nope" if "_nope_" in name else "rope"
      key = (parts[0], r["fmt"], pos)
      failing = r["first_k_below_0.9"] is not None
      pattern = "holes" if r["holes"] else ("edge" if failing else "none")
      agg[key][0] += 1
      agg[key][1] += pattern == "edge"
      agg[key][2] += pattern == "holes"
      rows.append([
        name,
        r["fmt"],
        f"{min(acc)}–{max(acc)}",
        r["first_k_below_0.9"],
        len(r["holes"]),
        f"{min(acc.values()):.2f}",
        pattern,
      ])
    out.append(f"\n### `{d.name}` ({len(rows)} models)\n")
    out.append(
      md_table(["group", "format", "pos", "models", "edge", "holes"], [[*k, *v] for k, v in sorted(agg.items())])
    )
    out.append("\n<details><summary>per model</summary>\n")
    out.append(md_table(["model", "format", "k range", "first k < 0.9", "holes", "min acc", "pattern"], rows))
    out.append("\n</details>\n")
  return out


def interventions(root: Path) -> list[str]:
  d = root / "bc5_interventions"
  out = ["\n## B-C5: interventions on the written trace (`eval/interventions.py`)\n"]
  out.append(
    "Per model, averaged over the k where the clean continuation is ≥ 0.9 accurate and over the intervention "
    "points j. follow = the answer equals the composition of the model's remaining inputs onto the state now "
    "written at step j (corrupt: a wrong state; foreign: another instance's prefix). Retention = (acc_foreign − "
    "chance) / (acc_clean − chance). Rule (proposal 7.4): H_A (the model computes on its written state) survives "
    "if corrupt-follow ≤ 0.2 and foreign retention ≥ 0.5; falsified if corrupt-follow ≥ 0.8 and retention ≤ 0.1. "
    "Probe: best linear-probe accuracy for the final answer over layers at SEP (before any CoT), against chance "
    "and against the s₁ positive control at the last layer. |acc − p^k|: mean gap between generation accuracy "
    "and teacher-forced per-step accuracy to the power k, over all probed k.\n"
  )
  rows, agg = [], defaultdict(list)
  for f in sorted(d.glob("*.json")):
    r = json.loads(f.read_text())
    cf, fr, sh, gap = [], [], [], []
    for row in r["rows"]:
      if row.get("p_pow_k") is not None and row.get("acc") is not None:
        gap.append(abs(row["acc"] - row["p_pow_k"]))
      for key, v in row.items():
        if not key.startswith("clean_j") or v["acc"] < 0.9:
          continue
        j = key[len("clean_") :]
        if f"corrupt_{j}" in row:
          cf.append(row[f"corrupt_{j}"]["follow"])
        if f"foreign_retention_{j}" in row:
          fr.append(row[f"foreign_retention_{j}"])
        if f"shuffle_{j}" in row:
          sh.append(row[f"shuffle_{j}"]["acc"])
    c, rt = (st.mean(cf) if cf else None), (st.mean(fr) if fr else None)
    verdict = ""
    if c is not None and rt is not None:
      verdict = "survives" if c <= 0.2 and rt >= 0.5 else ("falsified" if c >= 0.8 and rt <= 0.1 else "neither")
    pr = r.get("probe") or {}
    ans = max(pr["answer"]) if pr.get("answer") else None
    s1 = pr["s1"][-1] if pr.get("s1") else None
    fam = f.stem.split("__")[0]
    key = (r["group"], r["fmt"], r["pos"], r["n_layers"])
    agg[key].append((c, rt, ans, verdict, fam))
    rows.append([
      f.stem,
      r["group"],
      r["fmt"],
      r["pos"],
      r["n_layers"],
      r["k_star"],
      r.get("k_star_direct"),
      f"{c:.2f}" if c is not None else "",
      f"{rt:.2f}" if rt is not None else "",
      f"{st.mean(sh):.2f}" if sh else "",
      f"{ans:.3f}" if ans is not None else "",
      r["chance"],
      f"{s1:.2f}" if s1 is not None else "",
      f"{st.mean(gap):.3f}" if gap else "",
      verdict,
    ])
  summ = []
  for k, v in sorted(agg.items()):
    verdicts = defaultdict(int)
    for x in v:
      verdicts[x[3] or "n/a"] += 1
    summ.append([
      *k,
      len(v),
      med(x[0] for x in v),
      med(x[1] for x in v),
      med(x[2] for x in v),
      ", ".join(f"{a} {b}" for a, b in sorted(verdicts.items())),
    ])
  out.append(
    md_table(
      [
        "group",
        "format",
        "pos",
        "L",
        "models",
        "corrupt-follow (med)",
        "foreign retention (med)",
        "answer probe (med)",
        "verdicts",
      ],
      summ,
    )
  )
  out.append("\n<details><summary>per model</summary>\n")
  out.append(
    md_table(
      [
        "model",
        "group",
        "format",
        "pos",
        "L",
        "k*",
        "k* direct",
        "corrupt-follow",
        "foreign ret.",
        "shuffle acc",
        "answer probe",
        "chance",
        "s₁ probe",
        "|acc − p^k|",
        "H_A",
      ],
      rows,
    )
  )
  out.append("\n</details>\n")
  return out


FACTORS = (1.25, 1.5, 2.0)


def length(root: Path) -> list[str]:
  d = root / "bc6b_length"
  out = ["\n## B-C6b: length extrapolation of saved models (`eval/length_extrap.py`)\n"]
  out.append(
    "K = the longest trained length (final curriculum stage). Retention = acc(f·K) / acc(K). Prediction "
    "(Liu et al.): direct models on S4/Z60 fall off by 1.5–2×K, CoT and looped models do not. Summary: median "
    "retention over models; cells above a model's --k-cap are skipped and recorded in the per-model file.\n"
  )
  agg, n = defaultdict(lambda: defaultdict(list)), defaultdict(int)
  rows = []
  for f in sorted(d.glob("*.json")):
    r = json.loads(f.read_text())
    K = r["K_train"]
    # factors are 1.25 / 1.5 / 2 x K before rounding to an integer k; bucket back to the nominal factor
    ret = {min(FACTORS, key=lambda f: abs(f - int(k) / K)): v for k, v in r["retention"].items() if int(k) != K}
    key = (r["group"], r["fmt"], r["pos"])
    n[key] += 1
    for fct, v in ret.items():
      if v is not None:
        agg[key][fct].append(v)
    rows.append([
      f.stem,
      r["group"],
      r["fmt"],
      r["pos"],
      r["n_layers"],
      K,
      r["acc"].get(str(K)),
      "; ".join(f"{fct}×: {v}" for fct, v in sorted(ret.items())),
      len(r.get("skipped_ks", [])),
    ])
  facts = sorted({fct for v in agg.values() for fct in v})
  out.append(
    md_table(
      ["group", "format", "pos", "models", *[f"ret. {fct}×K" for fct in facts]],
      [[*k, n[k], *[med(agg[k].get(fct, [])) for fct in facts]] for k in sorted(n)],
    )
  )
  out.append("\n<details><summary>per model</summary>\n")
  out.append(md_table(["model", "group", "format", "pos", "L", "K", "acc(K)", "retention", "skipped k"], rows))
  out.append("\n</details>\n")
  return out


def fixed_point(root: Path) -> list[str]:
  d = root / "fixed_point"
  out = ["\n## Loops: fixed-point probe (`eval/fixed_point.py`)\n"]
  out.append(
    "One forward pass to 8× the trained loop count. acc@T: accuracy read after the trained count T; acc@2T, "
    "acc@8T likewise. turn: 1 − cos between successive read-out directions (→ 0 at a fixed point of what the "
    "head reads); norm: |h|/√d. Per model, at the largest k where acc@T ≥ 0.9 (else k = 2).\n"
  )
  rows = []
  for f in sorted(d.glob("*.json")):
    r = json.loads(f.read_text())
    T = r["trained_loops"]
    ks = sorted(r["by_k"], key=int)
    good = [k for k in ks if len(r["by_k"][k]["acc"]) > T - 1 and r["by_k"][k]["acc"][T - 1] >= 0.9]
    k = good[-1] if good else ks[0]
    v = r["by_k"][k]
    a, tn, nm = v["acc"], v["turn"], v["norm"]

    def at(xs, j):
      return f"{xs[min(j, len(xs)) - 1]:.3f}"

    rows.append([
      f.stem,
      T,
      r["n_unique"],
      k,
      at(a, T),
      at(a, 2 * T),
      at(a, 8 * T),
      at(tn, T),
      at(tn, 8 * T),
      at(nm, T),
      at(nm, 8 * T),
    ])
  out.append(
    md_table(
      ["model", "T", "unique blocks", "k", "acc@T", "acc@2T", "acc@8T", "turn@T", "turn@8T", "norm@T", "norm@8T"], rows
    )
  )
  return out


def bc6(root: Path) -> list[str]:
  out = ["\n## B-C6a/c: extrapolation tasks T3, T4, T6 (`train/extrap_trainer.py`)\n"]
  out.append(
    "k* per split (largest k with acc ≥ 0.9 at every k' ≤ k, on the split's own words). n1 = new instance, "
    "n3 = unseen adjacent combinations, n4 = backward query (absent from training), A5/PSL27 (T6) = a "
    "complexity class absent from training (training on Z12, S4, AGL(1,7)). N2 = accuracy at the n2 lengths "
    "(1.5× and 2× the longest trained length) on the training split. ctl = fraction of n4 / A5 words put into "
    "training (positive control).\n"
  )
  rows = []
  for fam in ("bc6_pilot", "bc6a_strategy", "bc6a_t4_patience4", "bc6c_t6", "b3_t6_short"):
    for f in sorted((root / fam).glob("*/final.json")):
      r = json.loads(f.read_text())
      n2 = r["acc"]["train"]
      n2s = ", ".join(f"{k}: {n2[str(k)]:.3f}" for k in r.get("n2_ks", []) if str(k) in n2)
      rows.append([
        fam,
        r["name"],
        " · ".join(f"{s} {k}" for s, k in r["k_star"].items()),
        n2s,
        r["stop_reason"],
        r["k_cur_final"],
      ])
  out.append(md_table(["family", "run", "k* per split", "N2 acc (train split)", "stop", "k_cur"], rows))
  return out


GEO_PREF = ("b1_size", "b1_main", "m_shapes", "p_main", "p_rand")  # run dirs the stitch screens used
STITCH_DIRS = ("b1_stitch", "p_stitch", "p_stitch_ctrl")


def _spearman(a, b) -> float:
  import numpy as np

  ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
  return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and np.std(ra) and np.std(rb) else float("nan")


def layer_geometry(root: Path) -> list[str]:
  import csv

  import numpy as np

  d = root / "layer_geometry"
  if not d.is_dir():
    return []
  master = {}
  csv_path = Path("research_notes/strand_b_results/runs_master.csv")
  if csv_path.exists():
    for r in csv.DictReader(csv_path.open()):
      master[(r["family"], r["name"])] = r
  geo = {}
  for f in sorted(d.glob("*.json")):
    fam, name, *base = f.stem.split("__")
    geo[(fam, name, bool(base))] = json.loads(f.read_text())

  def summ(g, k):
    """Summaries over layers 2..L: layer 1 updates the raw embedding (‖h_0‖ ≈ 0.3–0.9), so its ratio is
    5–20 and would dominate any participation measure."""
    b = g["by_k"].get(str(k))
    if b is None:
      return None
    ang, ratio, norm = np.array(b["ang"]), np.array(b["ratio"]), np.array(b["norm"])
    a, r = ang[1:], ratio[1:]
    h = len(a) // 2
    return {
      "L": len(ang),
      "acc": b["acc"],
      "eff": float(r.sum() ** 2 / (r**2).sum()),
      "ang_lo": a[:h].mean(),
      "ang_hi": a[h:].mean(),
      "ang_mid": float(np.median(a[len(a) // 3 : 2 * len(a) // 3])),
      "ratio_hi_lo": r[h:].mean() / r[:h].mean(),
      "norm_growth": norm[-1] / norm[1],
      "ratio": ratio,
    }

  def kstar(fam, name):
    r = master.get((fam, name))
    if not r:
      return ""
    return ("≥" if r["status"] != "estimate" else "") + r["k_star"]

  head = [
    "family",
    "model",
    "base?",
    "k*",
    "k",
    "acc",
    "eff. layers (2..L) / (L−1)",
    "ang 1st half",
    "ang 2nd half",
    "ang middle third (median)",
    "ratio 2nd/1st",
    "‖h_L‖/‖h_1‖",
  ]

  def row(fam, name, base, k):
    g = geo.get((fam, name, base))
    m = summ(g, k) if g else None
    if m is None:
      return None
    return [
      fam,
      name,
      "base" if base else "fine-tuned",
      "" if base else kstar(fam, name),
      k,
      f"{m['acc']:.2f}",
      f"{m['eff']:.1f} / {m['L'] - 1} = {m['eff'] / (m['L'] - 1):.2f}",
      f"{m['ang_lo']:.3f}",
      f"{m['ang_hi']:.3f}",
      f"{m['ang_mid']:.3f}",
      f"{m['ratio_hi_lo']:.2f}",
      f"{m['norm_growth']:.1f}",
    ]

  out = ["\n## Layer geometry of trained models (`eval/layer_geometry.py`)\n"]
  out.append(
    "Eval only, on fresh A5 words in the direct format, at the read-out position, averaged over n = 256 words. "
    "ang = arccos(cos(h_{l-1}, h_l))/π; ratio = ‖h_l − h_{l−1}‖/‖h_{l−1}‖; h_0 = block-stack input. "
    "eff. layers = (Σ ratio)²/Σ ratio² over layers 2..L, the number of layers that carry the updates "
    "(threshold-free; layer 1 is left out because it updates the near-zero embedding, ratio 5–20). "
    "Half and third splits are over layers 2..L. "
    "Tests the Curse-of-Depth reading (Sun et al. 2025; `literature.md` §2.5): idle deep layers would show as "
    "eff/L ≪ 1 and a small 2nd-half angle.\n"
  )
  sections = [
    (
      "A5 L24 d128: 1× (`b1_depth`) against 4× patience (`b1_patience4`)",
      [(f, f"A5_direct_L24_d128_rope_k128_s{s}", False) for f in ("b1_depth", "b1_patience4") for s in range(3)],
      24,
    ),
    (
      "Depth ladder at 1× and 4× patience (all A5 d128 RoPE cells)",
      sorted(
        (
          (f, n, b)
          for (f, n, b) in geo
          if f in ("b1_depth", "b1_patience4") and n.startswith("A5_direct") and "_d128_rope_" in n
        ),
        key=lambda t: (t[0], int(t[1].split("_L")[1].split("_")[0]), t[1]),
      ),
      8,
    ),
    (
      "Aspect ratio at ~3M parameters (`b1_aspect`)",
      sorted(((f, n, b) for (f, n, b) in geo if f == "b1_aspect"), key=lambda t: t[1]),
      8,
    ),
    (
      "Pythia-410M: base checkpoints and their fine-tunes (E4)",
      sorted(
        ((f, n, b) for (f, n, b) in geo if f == "p_pythia"),
        key=lambda t: (int(t[1].split("@step")[1].split("_")[0]), t[2], t[1]),
      ),
      8,
    ),
    (
      "Qwen3-0.6B: base, fine-tuned, continuation legs, random init, low lr",
      sorted(
        (
          (f, n, b)
          for (f, n, b) in geo
          if f.startswith("p_") and f != "p_pythia" and n.startswith("A5_direct_Qwen3-0.6B")
        ),
        key=lambda t: (t[1], t[0], t[2]),
      ),
      8,
    ),
  ]
  for title, keys, k in sections:
    rows = [r for key in keys if (r := row(*key, k))]
    if rows:
      out.append(f"\n### {title}, k = {k}\n")
      out.append(md_table(head, rows))

  # stitching: does repeating a window hurt less when its layers update less?
  srows = []
  for sd in STITCH_DIRS:
    for f in sorted((root / sd).glob("*.json")):
      name = f.stem
      key = next(((fam, name, False) for fam in GEO_PREF if (fam, name, False) in geo), None)
      if key is None:
        continue
      sched = json.loads(f.read_text())
      base_k = sched[0]["k_star"]
      ratio = np.array(geo[key]["by_k"]["8"]["ratio"])
      ratio[0] = np.nan  # layer 1: embedding update, not comparable
      xs, ys = [], []
      for s in sched[1:]:
        w = ratio[s["x"] : s["y"] + 1]
        if np.isnan(w).all():
          continue
        xs.append(np.nanmean(w))
        ys.append(s["k_star"] / base_k if base_k else 0.0)
      tol = np.mean([y >= 1 for y in ys])
      m = summ(geo[key], 8)
      srows.append([
        sd,
        name,
        key[0],
        base_k,
        kstar(key[0], name),
        len(ys),
        f"{tol:.2f}",
        f"{m['eff']:.1f} / {m['L'] - 1}",
        f"{np.nanmedian(ratio):.3f}",
        f"{_spearman(xs, ys):+.2f}",
      ])
  if srows:
    out.append("\n### Stitching tolerance against layer updates, k = 8\n")
    out.append(
      "Per stitch screen: share of schedules with stitched k\\* ≥ baseline; median per-layer ratio of the model; "
      "ρ = Spearman over schedules between the repeated window's mean ratio and stitched k\\*/baseline "
      "(negative = repeating low-update layers hurts less). The probed run is the one the screen used "
      "(its k\\* should equal the screen's baseline).\n"
    )
    out.append(
      md_table(
        [
          "screen",
          "model",
          "probed run",
          "screen baseline k*",
          "probed k*",
          "schedules",
          "≥ base",
          "eff. layers",
          "median ratio",
          "ρ(window ratio, stitched k*)",
        ],
        srows,
      )
    )

  out.append("\n<details><summary>per-layer ratio, k = 8</summary>\n")
  per = []
  for (fam, name, base), g in sorted(geo.items()):
    b = g["by_k"].get("8")
    if b:
      per.append([fam, name, "base" if base else "", " ".join(f"{x:.2f}" for x in b["ratio"])])
  out.append(md_table(["family", "model", "", "ratio per layer 1..L"], per))
  out.append("\n</details>\n")
  return out


def format_infer(root: Path) -> list[str]:
  out = ["## Format controls: saved models re-scored on 2,048 words per length (`eval/format_infer.py`)\n"]
  out.append(
    "Inference only, on the M4 Pro. Every model of a group is scored on the same words per k (seed 777 777, not used in "
    "training or in the final evaluation). `both` models are scored in direct and in trace mode with the weights fixed. "
    "The last column is the k\\* of the run's own final evaluation (n = 512). Training results: `fits.md` F11.\n"
  )
  rows, differ = [], 0
  for f in sorted((root / "format_infer").glob("*.json")):
    r = json.loads(f.read_text())
    family, name = f.stem.split("__")
    fin = json.loads((root / family / name / "final.json").read_text())
    for m, v in r["modes"].items():
      ref = fin["modes"][m]["k_star"] if "modes" in fin else fin["k_star"]
      differ += ref != v["k_star"]
      rows.append([family, name, m, v["k_star"], ref, "differs" if ref != v["k_star"] else ""])
  out.append(f"{len(rows)} model-mode pairs; k\\* differs from the run's final evaluation in {differ}.\n")
  out.append(md_table(["family", "model", "mode", "k* (n = 2048)", "k* (final, n = 512)", ""], rows) + "\n")
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", type=Path, default=RUNS_DIR / "strand_b")
  ap.add_argument("--out", type=Path, default=Path("research_notes/strand_b_results"))
  args = ap.parse_args()
  parts = [
    "# Strand B: eval-only results and B-C6 runs\n",
    "Generated by `python -m ttc_reasoning.strand_b.eval.eval_summary` from the files under `runs/strand_b`. "
    "Training runs of the B1 grid are in `runs_master.md`.\n",
  ]
  for fn in (probes, interventions, length, fixed_point, bc6, layer_geometry, format_infer):
    parts += fn(args.root)
  (args.out / "evals.md").write_text("\n".join(parts) + "\n")
  print(f"-> {args.out / 'evals.md'}")


if __name__ == "__main__":
  main()
