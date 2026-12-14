"""progress.py: TODO parsing, summary numbers, STATUS block rewrite."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import progress  # noqa: E402

SAMPLE = """# TODO

## P0 — First
- [x] P0.1 (agent) a
- [~] P0.2 (agent) b
- [ ] P0.3 (agent) c
- [-] P0.4 (agent) dropped

## P1 — Second
- [ ] P1.1 (agent) d
- [!] P1.2 (agent) e
"""


def test_parse_phases_and_marks():
    phases = progress.parse(SAMPLE)
    assert [p["id"] for p in phases] == ["P0", "P1"]
    assert [t[0] for t in phases[0]["tasks"]] == ["x", "~", " ", "-"]
    assert phases[1]["tasks"][1][:2] == ("!", "P1.2")


def test_summary_excludes_dropped_and_names_current_phase():
    s = progress.summarise(progress.parse(SAMPLE))
    assert "1/5 tasks done (20%)" in s       # 6 tasks, 1 dropped, 1 done
    assert "**Current phase:** P0 — First" in s
    assert "doing: P0.2" in s
    assert "BLOCKED" in s or "**Blocked:**" in s


def test_render_status_replaces_only_the_auto_block():
    existing = f"# STATUS\nnote\n{progress.BEGIN}\nold\n{progress.END}\nfooter\n"
    out = progress.render_status(existing, "new")
    assert "old" not in out and "new" in out
    assert out.startswith("# STATUS\nnote\n") and out.endswith("footer\n")


def test_render_status_appends_block_when_markers_missing():
    out = progress.render_status("# STATUS\n", "x")
    assert progress.BEGIN in out and progress.END in out


def test_real_todo_parses_with_unique_ids():
    text = progress.TODO.read_text(encoding="utf-8")
    ids = [t[1] for p in progress.parse(text) for t in p["tasks"]]
    assert ids and len(ids) == len(set(ids))
