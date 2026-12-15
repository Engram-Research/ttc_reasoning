"""Where every Strand B run executed: hardware, torch build and seed, with the evidence for each.

Runs before 30 Nov did not record their environment, so it is reconstructed here from what is on disk:

1. Grid logs. `train/grid.py` prints "N cells to run under <root>/strand_b/<family>" and "[i/n] <cell>" for each cell it
   starts, and the trainer prints {"resumed": "<root>/strand_b/<family>/<cell>"} when it resumes one. <root> tells the
   machine: /workspace/ttc_reasoning is a RunPod pod, /Users/md1/Desktop/ttc_reasoning this MacBook (M4 Pro),
   ~/ttc_m1 the second MacBook (M1 Pro; scripts/m1). Pod logs are pulled into runs/logs/ under their queue name, and
   the queue name gives the pod and its GPU (POD_QUEUES, from the bring-up logs in runs/remote_logs/ and the pod
   create / launch commands). Logs in runs/strand_b/<family>.log were written by local launches before the grid
   printed its root (M4 Pro).
2. Cells without any log line get an explicit entry in UNLOGGED with the reason.
3. From 30 Nov on, `train/grid.py` appends one line per start or resume to <cell>/env.jsonl (host, chip or GPU, torch,
   CUDA, Python, git commit, seed). Where it exists it overrides 1 and 2.

Torch: torch 2.15.0 everywhere. M4 Pro: .venv/…/torch-2.15.0.dist-info dated 18 Nov 14:53, before the first run, never
changed. M1 Pro: pinned torch==2.15.0 in scripts/m1/run.sh. Pods: scripts/remote/setup.sh printed
"torch 2.15.0+cu132 CUDA 13.2" on every pod whose setup output was kept (RTX 4090, RTX PRO 6000); the RTX 5090 pod ran
the same setup.sh but its output was not kept.

Seed: `seed` in each cell's config.json. It seeds torch / numpy / python (common.device.seed_everything) and the data
stream; periodic evaluations use seed 10 000 + step and the final evaluation seed 999 999 (train/trainer.py).

  python -m ttc_reasoning.strand_b.eval.provenance --out research_notes/strand_b_results
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ttc_reasoning.common.paths import RUNS_DIR

M4, M1 = "M4 Pro (local)", "M1 Pro (local)"
PRO, G4090, G5090 = "RTX PRO 6000 (RunPod)", "RTX 4090 (RunPod)", "RTX 5090 (RunPod)"
HARDWARE = {
  M4: ("MacBook Pro, Apple M4 Pro, MPS", "2.15.0", "fp32 on MPS; no torch.compile"),
  M1: ("MacBook Pro, Apple M1 Pro 32 GB, MPS", "2.15.0", "fp32 on MPS; no torch.compile"),
  PRO: ("NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB, RunPod", "2.15.0+cu132", "CUDA 13.2, driver 595.112.07"),
  G4090: ("NVIDIA GeForce RTX 4090 24 GB, RunPod", "2.15.0+cu132", "CUDA 13.2, driver 595.112.07"),
  G5090: ("NVIDIA GeForce RTX 5090, RunPod", "2.15.0+cu132 (recorded in env.jsonl for the b2_d64_heads and b3 runs; assumed for the earlier ones: same setup.sh, output not kept)", "CUDA 13.2"),
}
ROOTS = {"/workspace/ttc_reasoning": "pod", "/Users/md1/Desktop/ttc_reasoning": M4, "ttc_m1": M1}
# queue log name (runs/logs/<queue>_worker*.log) -> GPU. Every pod was created as `pods create <name> pro6000`
# except the two "small" pods: small-4090 ran queue_small; queue_small_extra was started on it for 3 minutes
# (26 Nov 21:00-21:03 UTC, killed, no cell finished) and then ran on small-5090 from 21:28 UTC.
POD_QUEUES = {"queue_small": G4090, "queue_small_extra": G5090}
# Cells with no log line anywhere, and why they are placed where they are.
UNLOGGED = [
  (
    r"bc6a_t4_patience4/T4_(direct|cot|cot_echo)_L8_d128_rope_k32_(s0|s1|ctl0\.05_s0)$",
    M1,
    "scripts/m1/run.sh queue (bc6a_t4_patience4_rope); the cells handed to the pods (scripts/m1/hand_off_to_pods.sh) "
    "are the s2 / NoPE ones, which are in the pod logs; arrived as the M1 results tarball without its logs",
  ),
  (
    r"b1_shapes/",
    PRO,
    "b1_shapes ran only on RTX PRO 6000 pods (queue_cot_scaling_b, then queue_pcont1_tail); these worker logs were "
    "overwritten by later pulls",
  ),
  (r"b1_cot_scaling_nope/", PRO, "family ran only on the RTX PRO 6000 pods; worker log overwritten"),
  (r"b1_dense/", PRO, "family ran only on the RTX PRO 6000 pods (queue_cot_scaling_a, queue_pcont1_tail)"),
  (r"(p_lr_pilot|p_main)/", PRO, "Tier P ran only on RTX PRO 6000 pods (queue_large_*); worker log overwritten"),
  (r"smoke_small_(locks|resume)/", M4, "local smoke test of the queue locks / resume (26 Nov), before the pods"),
]


# Eval-only outputs (no training; saved models evaluated). All ran on the M4 Pro: launched from scripts/local chains or
# local commands, logs in runs/logs/local_* or runs/strand_b/<family>.log (macOS-only torch warnings in the stitch logs).
EVAL_ONLY = {
  "b1_stitch": "runs/strand_b/b1_stitch.log (local launch)",
  "p_stitch": "runs/strand_b/p_stitch.log, p_stitch_try1.log (macOS torch warning in the log)",
  "p_stitch_w1": "runs/strand_b/p_stitch*.log (local launch)",
  "p_stitch_ctrl": "runs/strand_b/p_stitch_ctrl.log / p_stitch_ctrl.sh (local)",
  "p_stitch_confirm": "runs/strand_b/p_stitch_confirm.log (local)",
  "bc5_interventions": "scripts/local/chain_bc5_bc6b.sh; runs/logs/local_bc5.log",
  "bc6b_length": "scripts/local/chain_bc5_bc6b.sh; runs/logs/local_bc6b.log",
  "fixed_point": "scripts/local/after_chain_fixed_point.sh; runs/logs/local_fixed_point.log",
  "probe_cot": "local eval.probe command, 27 Nov",
  "probe_s4cot": "local eval.probe command, 27 Nov",
  "probe_e7": "runs/logs/local_probe_e7.log",
  "probe_e7_k2048": "scripts/local/chain_30h.sh; runs/logs/local_probe_e7b.log",
  "probe_e7_k2048_cont": "scripts/local/chain_30h.sh; runs/logs/local_probe_e7b.log",
  "layer_geometry": "local eval.layer_geometry chain, 29 Nov",
  "format_infer": "local eval.format_infer commands, 3 Dec",
}


def log_files(runs: Path) -> list[Path]:
  pats = ["logs/*", "strand_b/*.log", "remote_logs/*"]
  return sorted(p for pat in pats for p in runs.glob(pat) if p.is_file())


def pod_gpu(log: Path) -> str:
  q = re.sub(r"(_worker\d+|_w\d+|_prefetch|_status)?\.(log|out|txt)$", "", log.name)
  return POD_QUEUES.get(q, PRO)


def sessions(runs: Path) -> dict[tuple[str, str], list[tuple[int, str, str, str]]]:
  """(family, cell) -> [(step, hardware, evidence, first metrics line)], ordered by the step the session started
  from. Logs carry no timestamps and worker logs outlive the cells they started, so the step, not the file time,
  orders the sessions of a cell that moved. The grid prints "[i/n] cell" before every cell, also one it then resumes;
  such a start line is folded into the resume. A fresh start (step 0) keeps its first metrics line, so that when a
  cell was started from scratch on two machines the one whose metrics.jsonl survived can be identified."""
  under = re.compile(r"cells to run under (\S+?)/runs/strand_b/(\S+)")
  start = re.compile(r"^\[\d+/\d+\] (\S+)\s*$")
  res = re.compile(r"\"resumed\": \"(\S+?)/runs/strand_b/([^\"/]+)/([^\"/]+)\", \"step\": (\d+)")
  out = defaultdict(list)

  def where(root: str, log: Path) -> str:
    for k, v in ROOTS.items():
      if k in root:
        return pod_gpu(log) if v == "pod" else v
    return "unknown root " + root

  for log in log_files(runs):
    local_family_log = log.parent.name == "strand_b"
    fam, root = (log.stem, "/Users/md1/Desktop/ttc_reasoning") if local_family_log else (None, None)
    pending = None  # [key, hardware, evidence, first metrics line] of the last "[i/n]" line

    def flush():
      if pending:
        out[pending[0]].append((0, pending[1], pending[2], pending[3]))

    for line in log.read_text(errors="ignore").splitlines():
      if m := under.search(line):
        flush()
        pending, root, fam = None, m[1], m[2]
      elif (m := start.match(line)) and fam:
        flush()
        pending = [(fam, m[1]), where(root, log), f"started: {log.relative_to(runs)}", ""]
      elif m := res.search(line):
        if pending and pending[0] == (m[2], m[3]):
          pending = None
        out[(m[2], m[3])].append(
          (int(m[4]), where(m[1], log), f"resumed at step {m[4]}: {log.relative_to(runs)}", "")
        )
      elif pending and not pending[3] and line.startswith('{"step": '):
        pending[3] = line.strip()
    flush()
  return {k: sorted(set(v)) for k, v in out.items()}


def first_metrics_line(cell: Path) -> str:
  f = cell / "metrics.jsonl"
  if not f.exists():
    return ""
  with f.open() as fh:
    return fh.readline().strip()


def env_records(cell: Path) -> list[dict]:
  f = cell / "env.jsonl"
  return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def provenance(runs: Path = RUNS_DIR) -> list[dict]:
  ses = sessions(runs)
  rows = []
  for cell in sorted(p for p in (runs / "strand_b").glob("*/*") if p.is_dir() and (p / "config.json").exists()):
    fam, name = cell.parent.name, cell.name
    cfg = json.loads((cell / "config.json").read_text())
    env = env_records(cell)
    if env:
      norm = lambda h: G5090 if "5090" in h else G4090 if "4090" in h else PRO if "PRO 6000" in h else h
      hws = [(i, norm(e["hardware"])) for i, e in enumerate(env)]  # file order = chronological; i = env record, not step
      evidence, how = "env.jsonl written by the trainer", "recorded"
      torch_v = sorted({e["torch"] for e in env})
    elif (fam, name) in ses:
      ev = ses[(fam, name)]
      fresh = [e for e in ev if e[0] == 0]
      if len({e[1] for e in fresh}) > 1:  # started from scratch on more than one machine: keep the surviving one
        first = first_metrics_line(cell)
        keep = [e for e in fresh if e[3] and e[3] == first] or fresh[-1:]
        dropped = [e for e in fresh if e not in keep]
        ev = keep + [e for e in ev if e[0] > 0]
        note = "; abandoned from-scratch attempt(s), metrics.jsonl does not match: " + ", ".join(
          f"{e[1]} ({e[2]})" for e in dropped
        )
      else:
        note = ""
      hws = [(st, h) for st, h, _, _ in ev]
      evidence, how = "; ".join(e for _, _, e, _ in ev) + note, "log"
      torch_v = sorted({HARDWARE.get(h, ("", "?"))[1] for _, h in hws})
    else:
      hit = next(((h, why) for pat, h, why in UNLOGGED if re.search(pat, f"{fam}/{name}")), None)
      if hit is None:
        hws, evidence, how, torch_v = [(0, "unknown")], "no log line and no rule", "unknown", ["?"]
      else:
        hws, evidence, how, torch_v = [(0, hit[0])], hit[1], "inferred", [HARDWARE[hit[0]][1]]
    path = []  # [hardware, first step]
    for st, h in hws:
      if not path or path[-1][0] != h:
        path.append([h, st])
    moved = len(path) > 1
    rows.append({
      "family": fam,
      "name": name,
      "finished": (cell / "final.json").exists(),
      "seed": cfg.get("seed"),
      "hardware": path[-1][0],
      "hardware_path": " → ".join(f"{h} from step {st}" if moved else h for h, st in path),
      "torch": " / ".join(torch_v),
      "basis": how,
      "evidence": evidence,
    })
  return rows


def write(rows: list[dict], out: Path) -> None:
  with (out / "provenance.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  fin = [r for r in rows if r["finished"]]
  lines = [
    "# Strand B: where each run executed\n",
    "Generated by `python -m ttc_reasoning.strand_b.eval.provenance`; one row per run directory in "
    "`provenance.csv` (family, cell, seed, final hardware, every machine it ran on in order, torch, basis, evidence). "
    "The same hardware label is the `hw` column of `runs_master.md`. Method and sources: the module docstring.\n",
    "## Machines\n",
    "| label | hardware | torch | notes |\n|---|---|---|---|",
  ]
  lines += [f"| {k} | {v[0]} | {v[1]} | {v[2]} |" for k, v in HARDWARE.items()]
  lines.append(
    "\nPython 3.14 on every machine (pods: 3.14.0 from the setup logs; M4 Pro venv: 3.14.5 at the time of this "
    "audit). Precision: fp32 for every Tier X / M cell unless the name says bf16 (`b1_precision`, Tier P).\n"
  )
  lines.append(
    "**Basis.** *recorded*: `env.jsonl` written by the trainer at start / resume (from 30 Nov). *log*: a grid log "
    "line that started or resumed the cell, with the log's root path and queue name. *inferred*: no log line; placed "
    "by the rule in the evidence column. A cell that moved between machines (checkpoint copied, then resumed) lists "
    "every machine in `hardware_path`; its result was produced by the last one.\n"
  )
  lines.append(f"## Finished runs by family ({len(fin)} runs)\n")
  hw = list(HARDWARE)
  lines.append("| family | runs | " + " | ".join(hw) + " | moved | basis |\n|---|---|" + "---|" * (len(hw) + 2))
  for fam in sorted({r["family"] for r in fin}):
    rs = [r for r in fin if r["family"] == fam]
    c = Counter(r["hardware"] for r in rs)
    moved = sum("→" in r["hardware_path"] for r in rs)
    basis = ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["basis"] for r in rs).items()))
    lines.append(f"| {fam} | {len(rs)} | " + " | ".join(str(c.get(h, "")) for h in hw) + f" | {moved or ''} | {basis} |")
  tot = Counter(r["hardware"] for r in fin)
  lines.append(
    f"| **all** | {len(fin)} | " + " | ".join(str(tot.get(h, "")) for h in hw) +
    f" | {sum('→' in r['hardware_path'] for r in fin)} | " +
    ", ".join(f"{k} {v}" for k, v in sorted(Counter(r['basis'] for r in fin).items())) + " |"
  )
  lines.append("\n## Eval-only outputs (saved models, no training)\n\n| family | outputs | hardware | evidence |\n|---|---|---|---|")
  runs = RUNS_DIR / "strand_b"
  for fam, ev in EVAL_ONLY.items():
    n = len(list((runs / fam).glob("*.json"))) if (runs / fam).exists() else 0
    lines.append(f"| {fam} | {n} | {M4} | {ev} |")
  mv = [r for r in fin if "→" in r["hardware_path"]]
  if mv:
    lines.append("\n## Runs that moved between machines\n\n| family | cell | seed | path |\n|---|---|---|---|")
    lines += [f"| {r['family']} | {r['name']} | {r['seed']} | {r['hardware_path']} |" for r in mv]
  inf = [r for r in fin if r["basis"] != "log" and r["basis"] != "recorded"]
  if inf:
    lines.append("\n## Runs placed without a log line\n\n| family | cell | seed | hardware | why |\n|---|---|---|---|---|")
    lines += [f"| {r['family']} | {r['name']} | {r['seed']} | {r['hardware']} | {r['evidence']} |" for r in inf]
  (out / "provenance.md").write_text("\n".join(lines) + "\n")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--runs", type=Path, default=RUNS_DIR)
  ap.add_argument("--out", type=Path, default=Path("research_notes/strand_b_results"))
  a = ap.parse_args()
  rows = provenance(a.runs)
  write(rows, a.out)
  c = Counter((r["finished"], r["basis"]) for r in rows)
  print(f"{len(rows)} cells -> {a.out / 'provenance.md'}; {dict(c)}")


if __name__ == "__main__":
  main()
