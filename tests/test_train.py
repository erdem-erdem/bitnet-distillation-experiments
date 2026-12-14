import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts.eval.mnli import evaluate_mnli
from scripts.model.convert import convert_qwen3
from scripts.model.load import tiny_qwen3
from scripts.train import data as D
from scripts.train.loop import DistInfo
from scripts.train.stage2 import chunked_lm_loss, run_stage2
from scripts.train.stage3 import QKVCapture, run_stage3

CPU = DistInfo()


def enc(s: str) -> list[int]:
    if s in D.LABEL_WORDS:
        return [250 + D.LABEL_WORDS.index(s)]
    return [1 + ord(c) % 240 for c in s]


def make_rows(n, seed=0):
    r = np.random.default_rng(seed)
    words = ["cat", "dog", "sun", "moon", "tree"]
    rows = []
    for _ in range(n):
        a, b = r.choice(words, 2)
        rows.append({"premise": f"the {a} sits", "hypothesis": f"the {b} sits" if a != b else f"the {a} sits", "label": 0 if a == b else int(r.integers(1, 3))})
    return rows


S2_CFG = dict(seed=0, global_batch=4, micro_batch=2, steps=8, lr=3e-3, weight_decay=0.0, warmup_steps=1, min_ratio=0.0,
              schedule="linear", grad_clip=1.0, ckpt_every=4, log_every=2)


def make_tokens(tmp_path, n_tokens=4000, seq=16):
    arr = (np.arange(n_tokens) % 200 + 1).astype(np.uint32)
    p = tmp_path / "t.bin"
    D.write_token_file(p, [arr])
    return D.TokenFile(p, seq)


def test_chunked_loss_equals_full_value_and_grad():
    torch.manual_seed(0)
    h = torch.randn(37, 16, requires_grad=True)
    w = torch.randn(50, 16, requires_grad=True)
    t = torch.randint(0, 50, (37,))
    a = chunked_lm_loss(h, w, t, chunk=8)
    h2, w2 = h.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
    b = F.cross_entropy(h2 @ w2.T, t)
    assert torch.allclose(a, b, atol=1e-6)
    a.backward(); b.backward()
    assert torch.allclose(h.grad, h2.grad, atol=1e-6) and torch.allclose(w.grad, w2.grad, atol=1e-6)


def test_sampler_deterministic_and_world_independent():
    s = D.StepSampler(103, 8, seed=7)
    assert np.array_equal(s.indices(5), D.StepSampler(103, 8, seed=7).indices(5))
    g = s.indices(3)
    assert np.array_equal(np.concatenate([D.rank_slice(g, r, 2) for r in range(2)]), g)
    assert len(set(np.concatenate([s.indices(k) for k in range(s.steps_per_epoch)]))) == s.steps_per_epoch * 8   # no repeats in an epoch
    assert not np.array_equal(s.indices(0), s.indices(s.steps_per_epoch))                                   # new epoch, new order


def test_label_tokens_and_collate():
    ids = D.label_token_ids(enc)
    assert len(set(ids)) == 3
    ex, trunc = D.encode_mnli(enc, make_rows(3), max_len=512)
    assert trunc == 0
    b = D.collate(ex, ids, pad_id=0)
    assert (b["last_idx"] == b["attention_mask"].sum(1) - 1).all()
    assert b["input_ids"][0, b["last_idx"][0]] != 0
    with pytest.raises(ValueError):
        D.label_token_ids(lambda s: [1, 2])


def test_stage2_trains_and_resume_reproduces(tmp_path):
    toks = make_tokens(tmp_path)
    m1 = tiny_qwen3(); convert_qwen3(m1, True, True)
    m2 = copy.deepcopy(m1)
    run_stage2(m1, toks, S2_CFG, tmp_path / "a", CPU, precision="fp32")
    import json
    losses = [json.loads(l)["loss"] for l in open(tmp_path / "a" / "train.jsonl")]
    assert losses[-1] < losses[0]
    assert (tmp_path / "a" / ".done").exists()
    run_stage2(m2, toks, S2_CFG, tmp_path / "b", CPU, precision="fp32", max_steps=4)         # stop half way
    m3 = copy.deepcopy(m2)
    m3 = tiny_qwen3(); convert_qwen3(m3, True, True)
    run_stage2(m3, toks, S2_CFG, tmp_path / "b", CPU, precision="fp32")                         # resume from the checkpoint
    for (n, p), (_, q) in zip(m1.named_parameters(), m3.named_parameters()):
        assert torch.allclose(p, q, atol=1e-6), n


S3_CFG = dict(seed=0, global_batch=8, micro_batch=4, epochs=2, lr=3e-3, weight_decay=0.0, warmup_ratio=0.1, schedule="linear",
              grad_clip=1.0, log_every=1, ckpt_every=0, tau=5.0, lam=10.0, gamma=1e5, split_heads=2,
              relation_temperature=1.0, relation_layer=2)


def _setup(n=32):
    ex, _ = D.encode_mnli(enc, make_rows(n), 512)
    return ex, D.label_token_ids(enc)


def test_stage3_ce_overfits_and_eval_reads_it(tmp_path):
    ex, lab = _setup()
    m = tiny_qwen3()
    before = evaluate_mnli(m, ex, lab, 0, torch.device("cpu"), batch_size=8, precision="fp32")
    cfg = dict(S3_CFG, epochs=30)
    run_stage3(m, None, ex, lab, 0, cfg, tmp_path / "p", CPU, precision="fp32")
    after = evaluate_mnli(m, ex, lab, 0, torch.device("cpu"), batch_size=8, precision="fp32")
    assert after["loss"].mean() < before["loss"].mean() * 0.5
    assert after["accuracy"] >= before["accuracy"]


def test_eval_batch_composition_does_not_change_predictions_fp32():
    ex, lab = _setup(20)
    m = tiny_qwen3()
    a = evaluate_mnli(m, ex, lab, 0, torch.device("cpu"), batch_size=4, precision="fp32")
    b = evaluate_mnli(m, ex, lab, 0, torch.device("cpu"), batch_size=7, precision="fp32", order_seed=3)
    assert np.array_equal(a["pred"], b["pred"]) and np.allclose(a["loss"], b["loss"], atol=1e-4)


def test_stage3_distillation_runs_all_terms_and_teacher_frozen(tmp_path):
    import json
    ex, lab = _setup()
    teacher = tiny_qwen3(seed=1)
    student = tiny_qwen3(seed=0); convert_qwen3(student, True, True)
    t0 = copy.deepcopy(teacher.state_dict())
    run_stage3(student, teacher, ex, lab, 0, dict(S3_CFG, epochs=3), tmp_path / "d", CPU, precision="fp32")
    rec = [json.loads(l) for l in open(tmp_path / "d" / "train.jsonl")]
    assert {"ce", "ld", "ad", "total"} <= set(rec[0])
    assert all(np.isfinite(r["total"]) for r in rec)
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, t0[k])                                     # teacher untouched
    assert teacher.training is False


def test_distillation_loss_zero_when_student_equals_teacher():
    from scripts.train.stage3 import stage3_losses
    ex, lab = _setup(8)
    t = tiny_qwen3(seed=2)
    s = copy.deepcopy(t)
    cap_s, cap_t = QKVCapture(s, 2), QKVCapture(t, 2)
    batch = D.collate(ex, lab, 0)
    out = stage3_losses(s, t, batch, S3_CFG, cap_s, cap_t, torch.device("cpu"), __import__("contextlib").nullcontext())
    assert out["ld"].abs() < 1e-6 and out["ad"].abs() < 1e-6


def test_qkv_capture_shapes_gqa():
    m = tiny_qwen3()
    cap = QKVCapture(m, 1)
    m(torch.randint(0, 300, (2, 9)))
    q, k, v = cap.states()
    assert q.shape == (2, 4, 9, 16) and k.shape == (2, 2, 9, 16) and v.shape == (2, 2, 9, 16)
    cap.remove()


def test_stage3_losses_weighting():
    """The total is exactly CE + lambda * KD + gamma * AD built from the parts (EX-06): distinct lambda and gamma expose a swap."""
    from scripts.train.stage3 import stage3_losses
    ex, lab = _setup(8)
    t, s = tiny_qwen3(seed=2), tiny_qwen3(seed=3)
    cap_s, cap_t = QKVCapture(s, 2), QKVCapture(t, 2)
    cfg = dict(S3_CFG, lam=3.0, gamma=7.0, alpha=0.5)
    out = stage3_losses(s, t, D.collate(ex, lab, 0), cfg, cap_s, cap_t, torch.device("cpu"), __import__("contextlib").nullcontext())
    assert out["ce"] > 0 and out["ld"] > 0 and out["ad"] > 0
    assert torch.allclose(out["total"], out["ce"] + 3.0 * out["ld"] + 7.0 * out["ad"], rtol=1e-6)
    out1 = stage3_losses(s, t, D.collate(ex, lab, 0), dict(cfg, alpha=1.0), cap_s, cap_t, torch.device("cpu"), __import__("contextlib").nullcontext())
    assert torch.allclose(out["ad"] * 2, out1["ad"], rtol=1e-6)               # alpha multiplies the relation term only


def test_stage2_loss_shift_is_next_token():
    from scripts.train.stage2 import Stage2Module
    m = tiny_qwen3()
    ids = torch.randint(1, 250, (3, 12), generator=torch.Generator().manual_seed(1))
    got = Stage2Module(m, chunk=7)(ids)
    ref = F.cross_entropy(m(ids).logits[:, :-1].reshape(-1, 300), ids[:, 1:].reshape(-1))
    assert torch.allclose(got, ref, atol=1e-5)


def test_qkv_capture_equals_projection_outputs():
    m = tiny_qwen3()
    cap = QKVCapture(m, 1)
    attn = m.model.layers[1].self_attn
    got = {}
    attn.q_proj.register_forward_pre_hook(lambda _m, a: got.__setitem__("x", a[0].detach()))
    m(torch.randint(0, 300, (2, 9)))
    x = got["x"]
    q, k, v = cap.states()
    B, L, _ = x.shape
    assert torch.equal(q, attn.q_proj(x).view(B, L, 4, 16).transpose(1, 2))     # outputs of the projections, before q/k norm and RoPE
    assert torch.equal(k, attn.k_proj(x).view(B, L, 2, 16).transpose(1, 2))
    assert torch.equal(v, attn.v_proj(x).view(B, L, 2, 16).transpose(1, 2))


def test_micro_batch_size_does_not_change_the_step(tmp_path):
    """EX-09: one optimiser step is the same whatever the micro-batch (relation loss weighted by real tokens)."""
    ex, lab = _setup(16)
    ex = [D.Example(e.ids[: 5 + (i % 7)] if len(e.ids) > 5 + (i % 7) else e.ids, e.label) for i, e in enumerate(ex)]   # ragged lengths
    outs = []
    for mb in (8, 2):
        teacher = tiny_qwen3(seed=1)
        student = tiny_qwen3(seed=0)
        run_stage3(student, teacher, ex, lab, 0, dict(S3_CFG, epochs=1, micro_batch=mb, lr=1.0, eps=1.0, warmup_ratio=0.0), tmp_path / f"mb{mb}", CPU, precision="fp32", max_steps=1)
        outs.append(student)
    for (n, p), (_, q) in zip(outs[0].named_parameters(), outs[1].named_parameters()):
        assert torch.allclose(p, q, atol=1e-4, rtol=1e-3), n      # Adam eps 1.0 keeps the update smooth in the gradient, so float noise stays small


def test_non_finite_guard_stops_before_saving(tmp_path):
    from scripts.train.loop import assert_finite
    with pytest.raises(FloatingPointError):
        assert_finite(float("nan"), 1.0, 5)
    with pytest.raises(FloatingPointError):
        assert_finite(1.0, float("inf"), 5)
    assert_finite(1.0, 1.0, 5) is None
    # a poisoned parameter makes the run stop at the first log step and no .done is written
    ex, lab = _setup(16)
    m = tiny_qwen3()
    with torch.no_grad():
        m.model.layers[0].mlp.up_proj.weight[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        run_stage3(m, None, ex, lab, 0, dict(S3_CFG, epochs=1), tmp_path / "nan", CPU, precision="fp32")
    assert not (tmp_path / "nan" / ".done").exists()


def test_resume_refuses_a_different_configuration(tmp_path):
    ex, lab = _setup(16)
    run_stage3(tiny_qwen3(), None, ex, lab, 0, dict(S3_CFG, epochs=2, ckpt_every=1), tmp_path / "r", CPU, precision="fp32", max_steps=1)
    with pytest.raises(RuntimeError, match="different configuration"):
        run_stage3(tiny_qwen3(), None, ex, lab, 0, dict(S3_CFG, epochs=2, lr=1e-2, ckpt_every=1), tmp_path / "r", CPU, precision="fp32")


def test_stage2_rejects_uneven_micro_batches(tmp_path):
    toks = make_tokens(tmp_path)
    with pytest.raises(ValueError, match="micro-batches"):
        run_stage2(tiny_qwen3(), toks, dict(S2_CFG, global_batch=8, micro_batch=3), tmp_path / "u", CPU, precision="fp32")


def test_partial_checkpoint_is_not_consumed(tmp_path, monkeypatch):
    from scripts.exp import arms
    monkeypatch.setattr(arms, "RUNS", tmp_path)
    d = arms.train_dir("q3-0p6b", "psft", "final")
    d.mkdir(parents=True)
    (d / "ckpt.pt").write_bytes(b"partial")                      # periodic save exists, run not finished
    with pytest.raises(FileNotFoundError, match="not finished"):
        arms.load_arm("q3-0p6b", "psft", "final")
    assert arms.train_dir("q3-0p6b", "b2", "s2", "tok300m") != arms.train_dir("q3-0p6b", "b2", "s2")
