"""The whole experiment chain on a tiny random Qwen3 with a fake tokenizer and synthetic MNLI rows (no network):
P-SFT -> Stage 2 (B2, E) -> Stage 3 with distillation -> MNLI evaluation -> PTQ-0/PTQ-1 -> parity -> size -> master table.
It runs the real command-line code paths, so a typo in `scripts/exp` shows up here and not on the paid machine."""
import json

import numpy as np
import pytest
import torch

from scripts.common import ids
from scripts.exp import arms, inputs as I, measure, results, run
from scripts.model.convert import convert_qwen3
from scripts.model.load import tiny_qwen3
from scripts.train import data as D


class FakeTok:
    pad_token_id = 0
    eos_token_id = 299

    def encode(self, s, add_special_tokens=False):
        if s in D.LABEL_WORDS:
            return [250 + D.LABEL_WORDS.index(s)]
        return [1 + ord(c) % 240 for c in s]

    def __len__(self):
        return 300


def _rows(n, seed):
    r = np.random.default_rng(seed)
    w = ["cat", "dog", "sun", "moon", "tree"]
    out = []
    for _ in range(n):
        a, b = r.choice(w, 2)
        out.append({"premise": f"the {a} sits", "hypothesis": f"the {b} sits", "label": 0 if a == b else int(r.integers(1, 3))})
    return out


@pytest.fixture()
def world(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.common.paths.RUNS", tmp_path / "runs")
    monkeypatch.setattr(arms, "RUNS", tmp_path / "runs")
    import scripts.exp.results as R
    monkeypatch.setattr(R, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(run, "DATA", tmp_path / "data")

    def build(model_key, arm, dtype=torch.float32):
        m = tiny_qwen3(dtype=dtype)
        t, s = arms.ARCH[arm]
        if t or s:
            convert_qwen3(m, t, s)
        return m

    monkeypatch.setattr(arms, "build", build)
    monkeypatch.setattr(I, "tokenizer", lambda k="q3-0p6b": FakeTok())
    monkeypatch.setattr(I, "load_mnli", lambda split: _rows({"train": 64, "validation_matched": 24, "validation_mismatched": 24}[split], hash(split) % 99))
    monkeypatch.setattr("scripts.common.config.load", __import__("scripts.common.config", fromlist=["load"]).load)
    real = run.recipe

    def recipe(stage, allow):
        r = real(stage, True)
        if stage == "stage3_common":
            r.update(relation_layer=2, split_heads=2, epochs=1)
        return r

    monkeypatch.setattr(run, "recipe", recipe)
    # Stage-2 token file
    tok_path = tmp_path / "t.bin"
    D.write_token_file(tok_path, [(np.arange(200000) % 240 + 1).astype(np.uint32)])
    return tmp_path, tok_path


COMMON = ["--model", "q3-0p6b", "--allow-proposals", "--micro-batch", "8", "--log-every", "1", "--ckpt-every", "0"]


def test_full_chain(world, monkeypatch):
    tmp, tok_path = world
    monkeypatch.setattr(run, "init_dist", lambda: __import__("scripts.train.loop", fromlist=["x"]).DistInfo())
    run.main(["train-psft", *COMMON])
    assert (arms.train_dir("q3-0p6b", "psft", "final") / ".done").exists()
    for arm in ("b2", "e"):
        run.main(["train-s2", *COMMON, "--arm", arm, "--tokens", str(64 * 511 * 3), "--token-file", str(tok_path)])
        assert (arms.train_dir("q3-0p6b", arm, "s2") / ".done").exists()
        run.main(["train-s3", *COMMON, "--arm", arm])
        rec = [json.loads(l) for l in open(arms.train_dir("q3-0p6b", arm, "final") / "train.jsonl")]
        assert {"ce", "ld", "ad", "total"} <= set(rec[-1])
    run.main(["train-b1", *COMMON])
    run.main(["ptq", *COMMON, "--arm", "ptq0-psft"])
    for arm, stage in (("psft", "final"), ("b1", "final"), ("b2", "final"), ("e", "final"), ("ptq0-psft", "ptq")):
        run.main(["eval", *COMMON, "--arm", arm, "--stage", stage, "--suite", "mnli"])
    key = ids.run_key("q3-0p6b", "b2", "final", "k1", "mnli-m")
    r = results.read_result(key)
    assert 0.0 <= r["value"] <= 1.0 and "items" not in r
    items = results.read_items(key)
    assert items["correct"].shape == (24,)
    # paired bootstrap on two stored vectors
    from scripts.stats.bootstrap import paired_bootstrap
    a = results.read_items(key)["correct"]
    b = results.read_items(ids.run_key("q3-0p6b", "psft", "final", "k0", "mnli-m"))["correct"]
    assert paired_bootstrap(a, b, B=200, seed=1).n == 24
    counts = results.build_master(tmp / "master.csv", tmp / "local.csv", tmp / "runs")
    assert counts["local"] >= 10 and counts["master"] == 0       # rows measured on the CPU are local rows


def test_unsourced_proposals_block_a_real_run(monkeypatch):
    from scripts.common.config import UnsourcedValue, load
    r = load("recipe.yaml")
    r["stage3_common"]["lr"]["source"] = "proposal: test"
    monkeypatch.setattr(run, "load", lambda name: r)
    with pytest.raises(UnsourcedValue):
        run.recipe("stage3_common", allow_proposals=False)       # a value still marked `proposal` stops a non-pilot run
    assert run.recipe("stage3_common", allow_proposals=True)["lr"] == 2.0e-5


def test_decided_recipe_runs_without_the_pilot_flag():
    r = run.recipe("stage3_common", allow_proposals=False)
    assert r["epochs"] == 2 and r["relation_temperature"] == 5.0 and run.recipe("stage2", False)["seq_len"] == 512


def test_size_and_parity_commands(world, monkeypatch):
    tmp, _ = world
    monkeypatch.setattr(measure, "DATA", tmp / "data")
    monkeypatch.setattr(measure, "parity_prompts", lambda tok, n, length: (np.arange(n * length).reshape(n, length) % 290).astype(np.int64))
    monkeypatch.setattr(run, "init_dist", lambda: __import__("scripts.train.loop", fromlist=["x"]).DistInfo())
    run.main(["ptq", *COMMON, "--arm", "ptq0-p"])
    measure.main(["parity", "--model", "q3-0p6b", "--arm", "ptq0-p", "--stage", "ptq"])
    res = results.read_result(ids.run_key("q3-0p6b", "ptq0-p", "ptq", "k2", "parity", pair="k1k2"))
    assert res["value"] == 1.0 and res["meta"]["logits"]["max_abs_logit_diff"] == 0.0
    measure.main(["size", "--model", "q3-0p6b"])
    size = results.read_result(ids.run_key("q3-0p6b", "b2", "final", "k2", "size"))
    assert size["meta"]["ratio_ternary_layers_2bit"] > 7
