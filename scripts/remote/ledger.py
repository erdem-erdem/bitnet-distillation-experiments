"""GPU-hour ledger for the remote machine (budget: 15 GPU-hours summed over cards, SPEC section 8, O-1).

Every GPU job runs through `run`, which records wall-clock seconds x cards in `results/ledger.jsonl` (one line per job, appended after the job ends,
also when it fails or is interrupted). `report` prints the total and what is left; `need` exits non-zero when a planned job would not fit, so an agent
checks before it launches. Wall-clock times cards is the conservative reading of "GPU-hours" (a card that idles inside a job still counts).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from scripts.common.paths import RESULTS

LEDGER = RESULTS / "ledger.jsonl"
BUDGET_H = 15.0


def read(path: Path = LEDGER) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def used_hours(rows: list[dict]) -> float:
    return sum(r["gpu_seconds"] for r in rows) / 3600.0


def remaining(rows: list[dict], budget: float = BUDGET_H) -> float:
    return budget - used_hours(rows)


def append(row: dict, path: Path = LEDGER) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def run_job(label: str, cards: int, cmd: list[str], path: Path = LEDGER, budget: float = BUDGET_H) -> int:
    if cards < 1:
        raise ValueError("cards must be at least 1")
    t0 = time.time()
    try:
        rc = subprocess.call(cmd)
    except KeyboardInterrupt:
        rc = 130
    dt = time.time() - t0
    append({"label": label, "cards": cards, "wall_s": round(dt, 1), "gpu_seconds": round(dt * cards, 1), "returncode": rc,
            "start_unix": round(t0), "cmd": " ".join(cmd)[:300]}, path)
    left = remaining(read(path), budget)
    print(f"[ledger] {label}: {dt * cards / 3600:.3f} GPU-h (rc {rc}); used {used_hours(read(path)):.2f} of {budget} h, left {left:.2f} h", flush=True)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a command and record its GPU-hours")
    r.add_argument("--label", required=True)
    r.add_argument("--cards", type=int, required=True, help="number of cards the job occupies")
    r.add_argument("command", nargs=argparse.REMAINDER, help="after `--`")
    sub.add_parser("report")
    n = sub.add_parser("need", help="exit 1 if a planned job of this many GPU-hours would exceed the budget")
    n.add_argument("hours", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
        if not cmd:
            ap.error("no command after --")
        return run_job(a.label, a.cards, cmd)
    rows = read()
    if a.cmd == "report":
        by: dict[str, float] = {}
        for x in rows:
            by[x["label"]] = by.get(x["label"], 0.0) + x["gpu_seconds"] / 3600
        for k, v in by.items():
            print(f"{v:8.3f} h  {k}")
        print(f"used {used_hours(rows):.3f} h of {BUDGET_H} h; left {remaining(rows):.3f} h; jobs {len(rows)}")
        return 0
    left = remaining(rows)
    ok = a.hours <= left
    print(f"need {a.hours:.2f} h, left {left:.2f} h: {'fits' if ok else 'DOES NOT FIT: stop and ask the user'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
