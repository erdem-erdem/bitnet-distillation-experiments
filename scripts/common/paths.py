"""One place for every path. Nothing else in the repo builds a path by hand."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
REVIEWS = ROOT / "reviews"
RUNS = RESULTS / "runs"          # one folder per run key (raw files are git-ignored)
MASTER = RESULTS / "master.csv"  # remote headline rows only
LOCAL = RESULTS / "local.csv"    # rows measured on the local PC, with device and path


def run_dir(key: str) -> Path:
    d = RUNS / key
    d.mkdir(parents=True, exist_ok=True)
    return d


def done_marker(d: Path) -> Path:
    return d / ".done"
