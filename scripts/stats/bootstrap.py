"""Paired bootstrap over evaluation items (or perplexity windows) and the label rule of SCENARIOS (different / equivalent / inconclusive).

The interval covers evaluation-item sampling only (one training seed). Parameters (B, level, seed) come from configs/stats.yaml and are
fixed before the first result. The stats tool refuses to print arm differences until the threshold rule is recorded (D-10, DR2-06):
`require_rule_recorded()` looks for a `THRESHOLD-RULE:` line in progress/DECISIONS.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.common.config import load
from scripts.common.paths import ROOT


@dataclass
class Diff:
    mean_a: float
    mean_b: float
    diff: float          # a - b, in the unit of the vectors
    lo: float
    hi: float
    n: int


def paired_bootstrap(a: np.ndarray, b: np.ndarray, B: int | None = None, level: float | None = None, seed: int | None = None) -> Diff:
    """a, b: per-item vectors on the same items (1/0 correctness, or per-window NLL). Resamples item indices jointly."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired vectors must be 1-D and the same length (same items, same order)")
    cfg = load("stats.yaml")
    B = B or cfg["bootstrap_B"]
    level = level or cfg["interval_level"]
    seed = cfg["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    n = len(a)
    d = a - b
    idx = rng.integers(0, n, size=(B, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return Diff(float(a.mean()), float(b.mean()), float(d.mean()), float(lo), float(hi), n)


def label_difference(d: Diff, floor: float, margin: float, min_rule: float | None = None) -> str:
    """SCENARIOS definitions, in precedence: different, equivalent, inconclusive. Units are those of `d` (accuracy as a fraction:
    1 point = 0.01). `min_rule` is the minimum-difference rule chosen after results; it can only be stricter than the floor."""
    threshold = max(floor, min_rule or 0.0)
    excludes_zero = d.lo > 0 or d.hi < 0
    if excludes_zero and abs(d.diff) >= threshold:
        return "different"
    if -margin <= d.lo and d.hi <= margin:
        return "equivalent"
    return "inconclusive"


def require_rule_recorded(decisions: Path | None = None) -> None:
    path = decisions or ROOT / "progress" / "DECISIONS.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if "THRESHOLD-RULE:" not in text:
        raise PermissionError("arm differences stay blinded until the minimum-difference rule is recorded "
                              "(add a line 'THRESHOLD-RULE: ...' with the user's choice to progress/DECISIONS.md)")
