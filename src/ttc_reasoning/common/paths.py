"""Repository-relative paths. Data and run outputs are gitignored."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs"
CONFIGS_DIR = REPO_ROOT / "configs"
