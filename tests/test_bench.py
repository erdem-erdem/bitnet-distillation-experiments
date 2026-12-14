import copy

import numpy as np
import torch

from scripts.bench.parity import batch_spread, logit_parity, passes_k1_k2, weight_identity
from scripts.bench.timing import abba_order, resident_weight_bytes, run_cell, summarize
from scripts.model.convert import convert_qwen3
from scripts.model.load import tiny_qwen3
from scripts.pack.packed_model import to_k2

CPU = torch.device("cpu")


def _pair():
    k1 = tiny_qwen3(layers=2)
    convert_qwen3(k1, True, True)
    k2 = copy.deepcopy(k1)
    to_k2(k2)
    return k1, k2


def _prompts():
    return (np.arange(6 * 20).reshape(6, 20) % 290).astype(np.int64)


def test_weight_identity_and_logit_parity_k1_k2():
    k1, k2 = _pair()
    assert weight_identity(k1, k2)["pass"]
    res = logit_parity(k1, k2, _prompts(), CPU)
    assert res["top1_agreement_all"] == 1.0 and res["mean_kl"] < 1e-9 and res["max_abs_logit_diff"] == 0.0
    spread = batch_spread(k1, _prompts(), CPU)
    assert passes_k1_k2(res, spread)


def test_parity_detects_a_corrupted_packed_weight():
    k1, k2 = _pair()
    pm = next(m for m in k2.modules() if hasattr(m, "packed"))
    pm.packed[: pm.packed.numel() // 2] ^= 0b01010101          # flip trits
    assert not weight_identity(k1, k2)["pass"]
    assert not passes_k1_k2(logit_parity(k1, k2, _prompts(), CPU), batch_spread(k1, _prompts(), CPU))


def test_abba_alternates():
    assert abba_order(4) == ["A", "B", "B", "A", "A", "B", "B", "A"]


def test_run_cell_and_summary_cpu():
    m = tiny_qwen3(layers=2)
    prompt = torch.randint(0, 300, (2, 16))
    cells = [run_cell(m, prompt, 4, CPU, precision="fp32") for _ in range(3)]
    s = summarize(cells)
    assert s["ttft_ms"]["n"] == 3 and s["decode_tok_s"]["median"] > 0 and s["prefill_tok_s"]["median"] > 0


def test_k2_resident_bytes_far_below_latent():
    k1, k2 = _pair()
    assert resident_weight_bytes(k2) < resident_weight_bytes(k1) * 0.5
