import json

from scripts.common import ids
from scripts.exp.results import write_result
from scripts.exp.verify_results import check, planned_accuracy_keys


def test_planned_keys_are_all_valid_run_keys():
    for m in ("q3-0p6b", "q3-1p7b"):
        req, opt = planned_accuracy_keys(m)
        assert req and len(set(req + opt)) == len(req + opt)
        for k in req + opt:
            ids.parse_run_key(k)
    r06, _ = planned_accuracy_keys("q3-0p6b")
    r17, o17 = planned_accuracy_keys("q3-1p7b")
    assert not any("__b1__" in k for k in r17 + o17)                   # B1 is 0.6B only
    assert not any("__b2__" in k or "__e__" in k for k in r17)         # 1.7B conversion is optional
    assert not any("psft__final__k0__mnli" in k for k in r17)          # first thing the fallback drops


def test_verify_flags_missing_marker_and_na_rules(tmp_path, monkeypatch):
    import scripts.exp.results as R
    monkeypatch.setattr(R, "RUNS", tmp_path)
    req, _ = planned_accuracy_keys("q3-0p6b")
    for k in req[:5]:
        write_result(k, 0.5, "h100")
    write_result(req[5], None, "h100", na_reason="out of memory")
    rep = check(tmp_path, ["q3-0p6b"])
    assert len(rep["missing_required"]) == len(req) - 6
    assert req[5] in rep["na"] and not rep["problems"]
    (tmp_path / req[0] / ".done").unlink()
    assert any("no .done" in p for p in check(tmp_path, ["q3-0p6b"])["problems"])
    bad = tmp_path / "q3-0p6b__p__base__k1__wt2__s0"
    bad.mkdir()
    (bad / "result.json").write_text(json.dumps({"key": bad.name, "value": 1.0}))
    (bad / ".done").write_text("ok")
    assert any("invalid key" in p for p in check(tmp_path, ["q3-0p6b"])["problems"])
