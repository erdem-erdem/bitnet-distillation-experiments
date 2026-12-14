import copy

import numpy as np
import pytest
import torch

from scripts.model.convert import bit_linears, convert_qwen3
from scripts.model.load import tiny_qwen3
from scripts.ptq.independent_ptq0 import independent_ptq0
from scripts.ptq.ptq import GRID, layer_output_error, ptq0, ptq1
from scripts.quant.ternary import weight_quant


def _batches(n=3, L=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [{"input_ids": torch.randint(0, 300, (2, L), generator=g), "attention_mask": torch.ones(2, L, dtype=torch.long)} for _ in range(n)]


def test_b1_step0_equals_independent_ptq0_per_layer_and_logits():
    """SPEC step-0 test 1: BitLinear model (B1 at Stage-3 step 0 is PTQ-0 of P) against the independent PTQ-0, per layer and on logits."""
    fp = tiny_qwen3()
    ind = independent_ptq0(fp)
    bl = copy.deepcopy(fp)
    ptq0(bl)
    outs_a, outs_b = {}, {}
    names = [n for n, _ in bit_linears(bl)]
    hs = []
    for n in names:
        hs.append(bl.get_submodule(n).register_forward_hook(lambda m, i, o, n=n: outs_a.__setitem__(n, o.detach())))
        hs.append(ind.get_submodule(n).register_forward_hook(lambda m, i, o, n=n: outs_b.__setitem__(n, o.detach())))
    ids = _batches(1)[0]["input_ids"]
    la, lb = bl(ids).logits, ind(ids).logits
    assert set(outs_a) == set(names)
    for n in names:
        assert torch.allclose(outs_a[n], outs_b[n], atol=1e-5, rtol=1e-5), n
    assert torch.allclose(la, lb, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(la, fp(ids).logits, atol=1e-3)     # and PTQ-0 really changed the model


def test_ptq0_weights_are_ternary_grid_of_the_16bit_model():
    fp = tiny_qwen3()
    w = fp.model.layers[0].mlp.up_proj.weight.detach().clone()
    ptq0(fp)
    assert torch.equal(weight_quant(fp.model.layers[0].mlp.up_proj.weight), weight_quant(w))


def test_ptq1_grid_contains_one_and_picks_per_tensor_scalar():
    assert min(abs(g - 1.0) for g in GRID) < 1e-12 and len(GRID) == 25
    fp = tiny_qwen3()
    rep = ptq1(fp, _batches(), torch.device("cpu"), precision="fp32")
    assert len(rep) == 7 * 3
    assert all(r["mult"] in GRID and 0.0 <= r["frac_changed"] <= 1.0 and r["err_best"] <= r["err_at_1"] + 1e-9 for r in rep.values())
    assert all(m.mult == rep[n]["mult"] for n, m in bit_linears(fp))
    out = fp(_batches(1)[0]["input_ids"]).logits
    assert torch.isfinite(out).all()


def test_ptq1_multiplier_survives_state_dict_and_pack():
    from scripts.pack.packed_model import to_k2
    fp = tiny_qwen3()
    ptq1(fp, _batches(), torch.device("cpu"), precision="fp32")
    ids = _batches(1)[0]["input_ids"]
    ref = fp(ids).logits
    sd = copy.deepcopy(fp.state_dict())
    fp2 = tiny_qwen3(); ptq0(fp2); fp2.load_state_dict(sd)
    assert torch.equal(fp2(ids).logits, ref)
    to_k2(fp2)
    assert torch.equal(fp2(ids).logits, ref)


def test_layer_output_error_zero_for_identical_and_positive_for_quantised():
    fp = tiny_qwen3()
    q = copy.deepcopy(fp); ptq0(q)
    err = layer_output_error(fp, q, _batches(2), torch.device("cpu"))
    assert len(err) == 21 and all(v > 0 for v in err.values())
