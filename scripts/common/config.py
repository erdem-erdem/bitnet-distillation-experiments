"""YAML configs. Training recipes refuse to load while a value still has no source (SPEC section 5)."""
from __future__ import annotations

from pathlib import Path

import yaml

from scripts.common.paths import CONFIGS


def load(name: str, base: Path = CONFIGS) -> dict:
    with (base / name).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


class UnsourcedValue(RuntimeError):
    """A recipe value has no source; the stage that needs it is blocked (open question O-6)."""


def require_sourced(recipe: dict, stage: str) -> dict:
    """Return recipe[stage] values after checking every entry carries a source that is not UNSOURCED."""
    out = {}
    for key, entry in recipe[stage].items():
        if not isinstance(entry, dict) or "value" not in entry or "source" not in entry:
            raise UnsourcedValue(f"{stage}.{key}: needs {{value, source}}")
        src = str(entry["source"])
        if not src or src.upper().startswith("UNSOURCED"):
            raise UnsourcedValue(f"{stage}.{key}: no source (O-6)")
        out[key] = entry["value"]
    return out
