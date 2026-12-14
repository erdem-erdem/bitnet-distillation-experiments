"""Result rows: one folder per run key under results/runs (value, per-item vector, versions). `build_master` gathers them.

Headline rows come from the remote machine (device h100) and go to results/master.csv; rows measured on the local PC go to
results/local.csv with their device. Development-engine rows are never written here.
"""
from __future__ import annotations

import csv
import json
import platform
from pathlib import Path

import numpy as np

from scripts.common import ids
from scripts.common.paths import LOCAL, MASTER, RUNS, done_marker


def versions() -> dict:
    import torch
    import transformers

    v = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}
    try:
        import lm_eval
        v["lm_eval"] = lm_eval.__version__
    except Exception:
        pass
    return v


def write_result(key: str, value: float | None, device: str, na_reason: str | None = None, items: dict | None = None,
                 meta: dict | None = None) -> Path:
    ids.parse_run_key(key)                                # the key must be valid
    d = RUNS / key
    d.mkdir(parents=True, exist_ok=True)
    if value is None and not na_reason:
        raise ValueError("a missing value needs an NA reason")
    rec = {"key": key, "value": value, "NA": na_reason, "device": device, "versions": versions(), "meta": meta or {}}
    (d / "result.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    if items:
        np.savez_compressed(d / "items.npz", **items)
    done_marker(d).write_text("ok", encoding="utf-8")
    return d


def read_result(key: str) -> dict:
    return json.loads((RUNS / key / "result.json").read_text(encoding="utf-8"))


def read_items(key: str) -> dict:
    return dict(np.load(RUNS / key / "items.npz"))


def build_master(master: Path = MASTER, local: Path = LOCAL, runs: Path = RUNS) -> dict[str, int]:
    """Gather result folders into the two tables. Rows whose device is not an H100 (or `calc`, arithmetic from shapes) go to local.csv."""
    rows = {"master": [], "local": []}
    for d in sorted(runs.glob("*__*")):
        f = d / "result.json"
        if not f.exists() or not (d / ".done").exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        parsed = ids.parse_run_key(r["key"])
        row = {**{k: parsed[k] for k in ("model", "arm", "stage", "path", "eval", "seed")}, **parsed["extras"],
               "key": r["key"], "value": r["value"], "NA": r["NA"] or "", "device": r["device"]}
        rows["master" if r["device"] in ("h100", "calc") else "local"].append(row)     # `calc`: exact arithmetic from shapes, device independent
    for name, path in (("master", master), ("local", local)):
        data = rows[name]
        cols = sorted({k for r in data for k in r}, key=lambda k: (k not in ("key", "model", "arm", "stage", "path", "eval", "seed"), k))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols or ["key"])
            w.writeheader()
            w.writerows(data)
    return {k: len(v) for k, v in rows.items()}
