"""Table of the format-control runs (b3_formats, b3_both, b3_direct8k; *_p4: 4x patience): k* per seed for each format, depth and host.

  python -m ttc_reasoning.strand_b.eval.format_controls
"+" marks a lower bound (k* at the cap, or the run stopped by its step budget). k* of the two modes of a `both` run is
measured on the same weights and the same words.
"""

import json
from collections import defaultdict

from ttc_reasoning.common.paths import RUNS_DIR


def main() -> None:
  rows = defaultdict(dict)
  for fam in ("b3_formats", "b3_both", "b3_direct8k", "b3_formats_p4", "b3_both_p4"):
    for f in sorted((RUNS_DIR / "strand_b" / fam).glob("*/final.json")):
      fin, cfg = json.loads(f.read_text()), json.loads((f.parent / "config.json").read_text())
      envs = [json.loads(x) for x in (f.parent / "env.jsonl").read_text().splitlines()]
      host = "+".join(dict.fromkeys(e.get("runpod_pod_id") or e.get("host", "?") for e in envs))
      arms = {f"both:{m}": v["k_star"] for m, v in fin["modes"].items()} if "modes" in fin else {cfg["fmt"]: fin["k_star"]}
      if fam == "b3_direct8k":
        arms = {"direct 8k/4x": fin["k_star"]}
      if fam.endswith("_p4"):
        arms = {f"{a} (4x)": k for a, k in arms.items()}
      for arm, k in arms.items():
        bound = k >= cfg["k_train_max"] or fin["stop_reason"] == "budget"
        rows[host, cfg["n_layers"], cfg["pos"], arm][cfg["seed"]] = f"{k}{'+' if bound else ''} ({fin['steps_run'] // 1000}k)"
  order = ["direct", "direct 8k/4x", "fill_states", "copy", "cot", "cot_echo", "both:direct", "both:think_echo"]
  order = [x for a in order for x in (a, f"{a} (4x)")]
  print("| host | L | pos | arm | k* by seed (steps) |\n| --- | --- | --- | --- | --- |")
  for (host, L, pos, arm), v in sorted(rows.items(), key=lambda r: (r[0][0], -r[0][1], r[0][2], order.index(r[0][3]))):
    print(f"| {host} | {L} | {pos} | {arm} | " + ", ".join(f"s{s}: {v[s]}" for s in sorted(v)) + " |")


if __name__ == "__main__":
  main()
