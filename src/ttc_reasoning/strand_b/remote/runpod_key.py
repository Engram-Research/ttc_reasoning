"""RunPod API key from ./runpod.json ({"runpod_api_key": "..."}; a Python-style dict with single quotes is
accepted too), falling back to the RUNPOD_API_KEY environment variable. The key is never printed.

  export RUNPOD_API_KEY=$(python -m ttc_reasoning.strand_b.remote.runpod_key)
"""

import ast
import json
import os
import sys

from ttc_reasoning.common.paths import REPO_ROOT


def runpod_key() -> str:
  path = REPO_ROOT / "runpod.json"
  if path.exists():
    text = path.read_text()
    try:
      data = json.loads(text)
    except json.JSONDecodeError:
      data = ast.literal_eval(text)
    return data["runpod_api_key"].strip()
  if os.environ.get("RUNPOD_API_KEY"):
    return os.environ["RUNPOD_API_KEY"]
  raise SystemExit("no RunPod key: create ./runpod.json or set RUNPOD_API_KEY")


if __name__ == "__main__":
  sys.stdout.write(runpod_key())
