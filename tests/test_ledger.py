import sys

from scripts.remote import ledger as L


def test_run_records_cards_times_wall(tmp_path):
    p = tmp_path / "l.jsonl"
    rc = L.run_job("t", 2, [sys.executable, "-c", "import time; time.sleep(0.2)"], p, 15.0)
    rows = L.read(p)
    assert rc == 0 and len(rows) == 1 and rows[0]["cards"] == 2
    assert rows[0]["gpu_seconds"] >= 0.4 and abs(rows[0]["gpu_seconds"] - 2 * rows[0]["wall_s"]) < 0.2


def test_failed_job_is_still_charged(tmp_path):
    p = tmp_path / "l.jsonl"
    rc = L.run_job("bad", 1, [sys.executable, "-c", "raise SystemExit(3)"], p, 15.0)
    assert rc == 3 and L.read(p)[0]["returncode"] == 3


def test_remaining_and_need():
    rows = [{"gpu_seconds": 3600.0 * 14.5}]
    assert abs(L.remaining(rows) - 0.5) < 1e-9
