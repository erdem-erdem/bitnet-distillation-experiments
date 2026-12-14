"""Summarise progress/TODO.md into the auto block of progress/STATUS.md; append dated LOG entries.

    python scripts/progress.py            # rewrite the auto block of STATUS.md and print it
    python scripts/progress.py --check    # exit 1 if STATUS.md is stale (CI / pre-release)
    python scripts/progress.py --log "text"   # append "- YYYY-MM-DD HH:MM  text" to progress/LOG.md

Task line format (TODO.md):  - [ ] P1.2 (agent) text      marks: ' ' todo, '~' doing, 'x' done,
'!' blocked, '-' dropped (dropped tasks are excluded from the percentage).
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TODO = ROOT / "progress" / "TODO.md"
STATUS = ROOT / "progress" / "STATUS.md"
LOG = ROOT / "progress" / "LOG.md"

BEGIN, END = "<!-- AUTO:BEGIN -->", "<!-- AUTO:END -->"
TASK_RE = re.compile(r"^- \[(?P<mark>[ ~x!\-])\] (?P<id>P\d+\.\d+) (?P<text>.*)$")
PHASE_RE = re.compile(r"^## (?P<id>P\d+) — (?P<title>.*)$")


def parse(text: str) -> list[dict]:
    """Phases in file order, each with its tasks as (mark, id, text)."""
    phases: list[dict] = []
    for line in text.splitlines():
        m = PHASE_RE.match(line)
        if m:
            phases.append({"id": m["id"], "title": m["title"], "tasks": []})
            continue
        t = TASK_RE.match(line)
        if t and phases:
            phases[-1]["tasks"].append((t["mark"], t["id"], t["text"]))
    return phases


def _counts(tasks: list[tuple[str, str, str]]) -> dict[str, int]:
    c = {" ": 0, "~": 0, "x": 0, "!": 0, "-": 0}
    for mark, _, _ in tasks:
        c[mark] += 1
    return c


def summarise(phases: list[dict]) -> str:
    rows = ["| Phase | Title | Done | Doing | Blocked | Todo | Progress |", "|---|---|---|---|---|---|---|"]
    tot = {" ": 0, "~": 0, "x": 0, "!": 0, "-": 0}
    current = None
    for p in phases:
        c = _counts(p["tasks"])
        live = c[" "] + c["~"] + c["x"] + c["!"]
        pct = f"{100 * c['x'] / live:.0f}%" if live else "n/a"
        rows.append(f"| {p['id']} | {p['title']} | {c['x']} | {c['~']} | {c['!']} | {c[' ']} | {pct} |")
        for k in tot:
            tot[k] += c[k]
        if current is None and (c[" "] + c["~"] + c["!"]) > 0:
            current = p
    live = tot[" "] + tot["~"] + tot["x"] + tot["!"]
    overall = f"{100 * tot['x'] / live:.0f}%" if live else "n/a"
    out = [f"**Overall:** {tot['x']}/{live} tasks done ({overall}); {tot['~']} in progress, "
           f"{tot['!']} blocked, {tot['-']} dropped.", ""]
    out += rows
    out.append("")
    if current is None:
        out.append("**Current phase:** all phases complete.")
    else:
        out.append(f"**Current phase:** {current['id']} — {current['title']}")
        pending = [t for t in current["tasks"] if t[0] in (" ", "~", "!")]
        out.append("")
        out.append("**Next actions:**")
        labels = {"~": "doing", " ": "todo", "!": "BLOCKED"}
        for mark, tid, text in pending[:4]:
            out.append(f"- {labels[mark]}: {tid} {text}")
    blocked = [(tid, text) for p in phases for mark, tid, text in p["tasks"] if mark == "!"]
    if blocked:
        out.append("")
        out.append("**Blocked:**")
        out += [f"- {tid} {text}" for tid, text in blocked]
    return "\n".join(out)


def render_status(existing: str, block: str) -> str:
    if BEGIN in existing and END in existing:
        head, rest = existing.split(BEGIN, 1)
        _, tail = rest.split(END, 1)
        return f"{head}{BEGIN}\n{block}\n{END}{tail}"
    return f"{existing.rstrip()}\n\n{BEGIN}\n{block}\n{END}\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)

    if args.log:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with LOG.open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"- {stamp}  {args.log}\n")
        print(f"logged: {stamp}")
        return 0

    block = summarise(parse(TODO.read_text(encoding="utf-8")))
    existing = STATUS.read_text(encoding="utf-8") if STATUS.exists() else "# STATUS\n"
    new = render_status(existing, block)
    if args.check:
        if new != existing:
            print("STATUS.md is stale: run python scripts/progress.py", file=sys.stderr)
            return 1
        return 0
    STATUS.write_text(new, encoding="utf-8", newline="\n")
    print(block)
    return 0


if __name__ == "__main__":
    sys.exit(main())
