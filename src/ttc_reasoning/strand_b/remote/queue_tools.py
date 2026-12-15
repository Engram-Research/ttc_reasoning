"""Helpers for scripts/remote/run_queue.sh. A queue file lists YAML grid configs (repo-relative), one per
line, in run order; lines starting with "!" are shell commands run by worker 0; "#" starts a comment.

  python -m ttc_reasoning.strand_b.remote.queue_tools prefetch QUEUE     # download pretrained weights
  python -m ttc_reasoning.strand_b.remote.queue_tools clean-locks QUEUE  # remove stale cell locks
  python -m ttc_reasoning.strand_b.remote.queue_tools status QUEUE       # done / failed / todo per config
  python -m ttc_reasoning.strand_b.remote.queue_tools remaining QUEUE    # "<todo> <running>" (worker loop)
"""

import argparse
from pathlib import Path

import yaml

from ttc_reasoning.common.paths import REPO_ROOT, RUNS_DIR
from ttc_reasoning.strand_b.train.grid import cells


def configs(queue: Path) -> list[Path]:
  out = []
  for ln in queue.read_text().splitlines():
    ln = ln.split("#")[0].strip()
    if ln and not ln.startswith("!"):
      out.append(REPO_ROOT / ln)
  return out


def models_in(spec: dict) -> list[str]:
  out = []
  for block in [spec.get("base", {}), *spec.get("grids", [spec.get("grid", {})])]:
    vals = block.get("pretrained", [])
    for v in vals if isinstance(vals, list) else [vals]:
      if v and v not in out:
        out.append(v)
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("cmd", choices=["prefetch", "clean-locks", "status", "remaining"])
  ap.add_argument("queue", type=Path)
  args = ap.parse_args()
  specs = [(c, yaml.safe_load(c.read_text())) for c in configs(args.queue)]
  if args.cmd == "prefetch":
    from huggingface_hub import snapshot_download

    seen = []
    for _, spec in specs:
      seen += [m for m in models_in(spec) if m not in seen]
    for m in seen:
      print(f"prefetch {m}", flush=True)
      snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"])
    print("prefetch done", flush=True)
  elif args.cmd == "clean-locks":
    n = 0
    for _, spec in specs:
      root = RUNS_DIR / "strand_b" / spec.get("experiment", "b1")
      for lock in root.glob("*/.lock"):
        lock.unlink()
        n += 1
    print(f"removed {n} stale locks")
  elif args.cmd == "remaining":  # "<todo> <running>": todo = neither done nor failed
    todo = running = 0
    for _, spec in specs:
      root = RUNS_DIR / "strand_b" / spec.get("experiment", "b1")
      for c in cells(spec):
        d = root / c.name()
        if not (d / "final.json").exists() and not (d / "failed.json").exists():
          todo += 1
          running += (d / ".lock").exists()
    print(todo, running)
  else:
    for path, spec in specs:
      root = RUNS_DIR / "strand_b" / spec.get("experiment", "b1")
      cs = cells(spec)
      done = sum((root / c.name() / "final.json").exists() for c in cs)
      failed = sum(
        (root / c.name() / "failed.json").exists() and not (root / c.name() / "final.json").exists() for c in cs
      )
      running = sum((root / c.name() / ".lock").exists() for c in cs)
      print(f"{path.name:28s} done {done:3d}/{len(cs):3d}  running {running}  failed {failed}")


if __name__ == "__main__":
  main()
