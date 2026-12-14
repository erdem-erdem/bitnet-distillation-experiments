import math

import numpy as np
import pytest
import torch

from scripts.common import ids
from scripts.eval.decontam import EvalIndex, rates, scan_documents, words
from scripts.eval.ppl import make_windows, perplexity, window_nll
from scripts.model.load import tiny_qwen3
from scripts.stats.bootstrap import Diff, label_difference, paired_bootstrap, require_rule_recorded


def test_bootstrap_known_answer_and_pairing():
    rng = np.random.default_rng(0)
    a = (rng.random(2000) < 0.80).astype(float)
    b = a.copy()
    flip = rng.random(2000) < 0.05
    b[flip] = 1 - b[flip]
    d = paired_bootstrap(a, b, B=2000, seed=1)
    assert abs(d.diff - (a.mean() - b.mean())) < 1e-12
    assert d.lo < d.diff < d.hi
    unpaired_se = math.sqrt(a.var() / 2000 + b.var() / 2000)
    assert (d.hi - d.lo) / 3.92 < unpaired_se                     # pairing narrows the interval
    same = paired_bootstrap(a, a.copy(), B=500, seed=1)
    assert same.diff == 0 and same.lo == 0 and same.hi == 0
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[:-1])


def test_bootstrap_coverage_roughly_nominal():
    rng = np.random.default_rng(5)
    hit = 0
    for _ in range(60):
        a = (rng.random(400) < 0.7).astype(float)
        b = (rng.random(400) < 0.7).astype(float)
        d = paired_bootstrap(a, b, B=500, seed=int(rng.integers(1 << 30)))
        hit += d.lo <= 0 <= d.hi
    assert hit >= 51                                              # 95% nominal, 60 trials


def test_labels_follow_precedence():
    assert label_difference(Diff(0, 0, 0.03, 0.02, 0.04, 100), floor=0.01, margin=0.01) == "different"
    assert label_difference(Diff(0, 0, 0.006, 0.004, 0.008, 100), floor=0.01, margin=0.01) == "equivalent"   # clear but under the floor, inside margin
    assert label_difference(Diff(0, 0, 0.006, 0.002, 0.015, 100), floor=0.01, margin=0.01) == "inconclusive"
    assert label_difference(Diff(0, 0, 0.0, -0.02, 0.02, 100), floor=0.01, margin=0.01) == "inconclusive"   # underpowered is not equivalent
    assert label_difference(Diff(0, 0, 0.012, 0.011, 0.013, 100), floor=0.01, margin=0.01, min_rule=0.02) == "inconclusive"


def test_blinding_requires_recorded_rule(tmp_path):
    p = tmp_path / "D.md"
    p.write_text("nothing\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        require_rule_recorded(p)
    p.write_text("THRESHOLD-RULE: larger of noise floor and half-width\n", encoding="utf-8")
    require_rule_recorded(p)


def test_decontam_long_and_short_items():
    long_item = " ".join(f"w{i}" for i in range(20))
    idx = EvalIndex({"a": [long_item, "short answer here with enough words to count"], "b": ["completely different text about cats and dogs and more words to exceed thirteen words total ok"]}, n=13)
    doc_hit = "intro " + " ".join(f"w{i}" for i in range(3, 18)) + " outro"       # shares a 13-gram with item 0
    doc_short = "some text. Short, answer here! With enough words, to count: more text"
    doc_clean = "nothing in common whatsoever with any evaluation item"
    keep, hits = scan_documents([doc_hit, doc_short, doc_clean], idx)
    assert keep == [False, False, True]
    assert hits["a"] == {0, 1} and hits["b"] == set()
    r = rates(hits, idx.items)
    assert r["a"]["rate"] == 1.0 and r["b"]["hit"] == 0
    assert words("Hello, World-42!") == ["hello", "world", "42"]


def test_decontam_ignores_tiny_items_instead_of_dropping_the_corpus():
    idx = EvalIndex({"wt2": ["Gameplay", "Reception", "= History ="], "x": ["a b c d e f g h i"]}, n=13)
    keep, hits = scan_documents(["the gameplay and reception and history were fine"], idx)
    assert keep == [True] and not hits["wt2"]
    assert idx.unscanned["wt2"] == 3 and idx.unscanned["x"] == 0
    keep, hits = scan_documents(["we see a b c d e f g h i inside"], idx)
    assert keep == [False] and hits["x"] == {0}


def test_windows_and_perplexity_known_answer():
    toks = np.arange(1050) % 280
    w = make_windows(toks, 100)
    assert w.shape == (10, 100)
    m = tiny_qwen3()
    nll = window_nll(m, w, torch.device("cpu"), batch_size=3, precision="fp32")
    assert nll.shape == (10,) and np.all(nll > 0)
    # uniform random model has perplexity close to the vocabulary size
    assert 0.5 * 300 < perplexity(nll) < 2 * 300
    nll2 = window_nll(m, w, torch.device("cpu"), batch_size=7, precision="fp32")
    assert np.allclose(nll, nll2, atol=1e-5)


def test_run_keys_validity_matrix():
    k = ids.run_key("q3-0p6b", "b2", "final", "k1", "mnli-m")
    assert k == "q3-0p6b__b2__final__k1__mnli-m__s0"
    assert ids.parse_run_key(k)["arm"] == "b2"
    k2 = ids.run_key("q3-0p6b", "b2", "final", "k2", "decode", bs=1, ctx=512, rep=0, dev="h100")
    assert k2.endswith("bs=1__ctx=512__dev=h100__rep=0")
    assert ids.parse_run_key(k2)["extras"]["bs"] == "1"
    assert ids.run_key("q3-0p6b", "b2", "s2", "k1", "wt2", tok=300) != ids.run_key("q3-0p6b", "b2", "s2", "k1", "wt2", tok=0)
    assert ids.run_key("q3-0p6b", "ptq1-psft", "ptq", "k1", "mnli-m")
    bad = [("q3-0p6b", "ptq1-psft", "ptq", "k1", "wt2", {}),            # PTQ on P-SFT has MNLI only
           ("q3-0p6b", "ptq1-p", "ptq", "k1", "mnli-m", {}),
           ("q3-0p6b", "b2", "final", "k0", "mnli-m", {}),              # ternary accuracy is k1
           ("q3-0p6b", "p", "base", "k1", "wt2", {}),
           ("q3-1p7b", "b1", "final", "k1", "mnli-m", {}),
           ("q3-0p6b", "b2", "final", "k2", "decode", {}),              # efficiency needs its cell fields
           ("q3-0p6b", "b2", "final", "k1", "mnli-m", {"bs": 1}),       # accuracy has no cell fields
           ("q3-0p6b", "e", "ptq", "k0", "wt2", {})]
    for model, arm, stage, path, ev, ex in bad:
        with pytest.raises(ids.KeyError_):
            ids.run_key(model, arm, stage, path, ev, **ex)
    with pytest.raises(ids.KeyError_):
        ids.parse_run_key("garbage")
