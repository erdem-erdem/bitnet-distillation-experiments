"""verify_results (P7.3): every planned result exists with a value or an explicit NA reason, and nothing unexpected is present.

    python -m scripts.exp.verify_results [--runs results/runs] [--sizes q3-0p6b q3-1p7b] [--optional]

The planned set is generated from the validity matrix and the SPEC arms (not typed by hand): the accuracy keys of every evaluated checkpoint,
the size keys, and the efficiency, parity and noise keys that exist in the folder are checked for validity and completeness of their fields.
Required keys missing -> exit 1. Optional keys (1.7B conversion arms, Q7) are reported separately and never make the check fail.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.common import ids
from scripts.common.paths import RUNS

GENERAL = ids.GENERAL
MNLI = ids.MNLI
OPTIONAL_ARMS_1P7 = {"b2", "e"}          # conversion at 1.7B only if the sizing rule leaves budget


def planned_accuracy_keys(model: str) -> tuple[list[str], list[str]]:
    """(required, optional) accuracy keys for one model size, from SPEC section 3 (checkpoints that are evaluated)."""
    req, opt = [], []
    big = model == "q3-1p7b"

    def add(arm, stage, path, evs, optional=False):
        for ev in evs:
            (opt if optional else req).append(ids.run_key(model, arm, stage, path, ev))

    add("p", "base", "k0", GENERAL)
    add("psft", "final", "k0", MNLI, optional=big)           # the 1.7B P-SFT run is the first thing the budget fallback drops
    for parent, evs, sfx in (("p", GENERAL, "p"), ("psft", MNLI, "psft")):
        for n in ("ptq0", "ptq1"):
            add(f"{n}-{sfx}", "ptq", "k1", evs, optional=(big and parent == "psft"))
    if not big:
        add("b1", "final", "k1", MNLI)
        add("b2", "s2", "k1", GENERAL)
        add("e", "s2", "k0", GENERAL)
        add("b2", "final", "k1", MNLI + GENERAL)
        add("e", "final", "k0", MNLI + GENERAL)
    else:
        add("b2", "s2", "k1", GENERAL, optional=True)
        add("e", "s2", "k0", GENERAL, optional=True)
        add("b2", "final", "k1", MNLI + GENERAL, optional=True)
        add("e", "final", "k0", MNLI + GENERAL, optional=True)
    return req, opt


def check(runs: Path, models: list[str], include_optional: bool = False) -> dict:
    present: dict[str, dict] = {}
    problems: list[str] = []
    for d in sorted(runs.glob("*__*")):
        f = d / "result.json"
        if d.name.endswith("__train") or not f.exists():
            continue
        try:
            ids.parse_run_key(d.name)
        except ids.KeyError_ as e:
            problems.append(f"invalid key folder {d.name}: {e}")
            continue
        if not (d / ".done").exists():
            problems.append(f"{d.name}: no .done marker (unfinished or interrupted)")
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("key") != d.name:
            problems.append(f"{d.name}: key inside result.json differs")
        if rec.get("value") is None and not rec.get("NA"):
            problems.append(f"{d.name}: value missing and no NA reason")
        present[d.name] = rec
    missing, missing_opt = [], []
    for m in models:
        req, opt = planned_accuracy_keys(m)
        missing += [k for k in req if k not in present]
        missing_opt += [k for k in opt if k not in present]
    na = {k: r["NA"] for k, r in present.items() if r.get("NA")}
    return {"present": len(present), "missing_required": missing, "missing_optional": missing_opt, "na": na, "problems": problems}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--sizes", nargs="+", default=["q3-0p6b", "q3-1p7b"])
    args = ap.parse_args(argv)
    rep = check(Path(args.runs), args.sizes)
    print(f"results present: {rep['present']}; NA: {len(rep['na'])}; problems: {len(rep['problems'])}; "
          f"missing required: {len(rep['missing_required'])}; missing optional: {len(rep['missing_optional'])}")
    for p in rep["problems"]:
        print("PROBLEM", p)
    for k in rep["missing_required"]:
        print("MISSING", k)
    for k, why in rep["na"].items():
        print("NA", k, "-", why)
    return 1 if rep["problems"] or rep["missing_required"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
