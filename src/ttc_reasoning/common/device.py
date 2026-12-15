"""Device selection and reproducibility helpers."""

import os
import random

import numpy as np
import torch


def get_device(prefer: str | None = None) -> torch.device:
  """Return the requested device, else CUDA, else MPS, else CPU."""
  if prefer is not None:
    return torch.device(prefer)
  if torch.cuda.is_available():
    return torch.device("cuda")
  if torch.backends.mps.is_available():
    return torch.device("mps")
  return torch.device("cpu")


def seed_everything(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  os.environ["PYTHONHASHSEED"] = str(seed)


def sync(device: torch.device) -> None:
  """Block until queued kernels finish (needed for honest timings on MPS)."""
  if device.type == "mps":
    torch.mps.synchronize()
  elif device.type == "cuda":
    torch.cuda.synchronize()


def environment(device: torch.device) -> dict:
  """Where and with what this process runs: host, chip / GPU, torch, CUDA, Python, git commit, and a short hardware
  label in the vocabulary of strand_b/eval/provenance.py (e.g. "M4 Pro (local)", "RTX PRO 6000 (RunPod)")."""
  import platform
  import socket
  import subprocess
  import sys
  import time

  def run(*cmd: str) -> str:
    try:
      return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
      return ""

  env = {
    "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "host": socket.gethostname(),
    "platform": platform.platform(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "numpy": np.__version__,
    "device": device.type,
    "runpod_pod_id": os.environ.get("RUNPOD_POD_ID", ""),
    "git_commit": run("git", "-C", os.path.dirname(__file__), "rev-parse", "--short", "HEAD"),
    "argv": " ".join(sys.argv),
  }
  if device.type == "cuda":
    p = torch.cuda.get_device_properties(device)
    env.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30), cuda=torch.version.cuda)
    short = next((k for k in ("RTX PRO 6000", "RTX 5090", "RTX 4090", "H100", "A100") if k in p.name), p.name)
    env["hardware"] = f"{short} ({'RunPod' if env['runpod_pod_id'] else 'CUDA'})"
  else:
    chip = run("sysctl", "-n", "machdep.cpu.brand_string") if sys.platform == "darwin" else platform.processor()
    env["chip"] = chip
    env["hardware"] = f"{chip.removeprefix('Apple ')} (local)" if chip else f"{device.type} (local)"
  return env
