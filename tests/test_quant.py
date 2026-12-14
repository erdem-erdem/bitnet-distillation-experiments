"""Quantiser contract (guide section 4.2 quant/): bit-exact against the BitNet reference rules, STE, edge cases."""
import pytest
import torch

from scripts.quant.ternary import BitLinear, act_quant, act_quant_ste, weight_quant, weight_quant_ste


# --- verbatim reference rules (microsoft/BitNet @ 0b341e58) ---------------------------------------------------------
def ref_weight_quant(weight):  # utils/convert-hf-to-gguf-bitnet.py, class BitnetModel.weight_quant
    dtype = weight.dtype
    weight = weight.float()
    s = 1 / weight.abs().mean().clamp(min=1e-5)
    result = (weight * s).round().clamp(-1, 1) / s
    return result.type(dtype)


def ref_quant_input(input):  # gpu/model.py, BitLinearKernel-style fake quant (second quant_input)
    s = 127 / input.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)
    return (input * s).round().clamp(-128, 127) / s


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_weight_quant_bit_exact(dtype):
    g = torch.Generator().manual_seed(0)
    for shape in [(64, 64), (1, 7), (300, 17)]:
        w = (torch.randn(*shape, generator=g) * 0.05).to(dtype)
        assert torch.equal(weight_quant(w).to(dtype), ref_weight_quant(w))


def test_act_quant_bit_exact():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, 9, 33, generator=g) * 3
    x[0, 0, 0] = 50.0  # outlier
    assert torch.equal(act_quant(x), ref_quant_input(x.clone()))


def test_weight_ternary_values_and_ties():
    w = torch.tensor([[1.0, -1.0, 0.0, 0.5, -0.5, 0.25]])
    q = weight_quant(w)
    s = 1 / w.abs().mean()
    levels = (q * s).round()
    assert set(levels.flatten().tolist()) <= {-1.0, 0.0, 1.0}
    # tie handling pinned: torch.round is half-to-even
    assert torch.round(torch.tensor([0.5, 1.5, 2.5])).tolist() == [0.0, 2.0, 2.0]


def test_edge_all_zero_and_eps_clamp():
    z = torch.zeros(8, 8)
    assert torch.equal(weight_quant(z), torch.zeros(8, 8))          # mean clamped at 1e-5, no NaN/inf
    assert torch.equal(act_quant(torch.zeros(3, 5)), torch.zeros(3, 5))
    tiny = torch.full((4, 4), 1e-9)
    assert torch.isfinite(weight_quant(tiny)).all()


def test_act_per_token_scale_independent():
    x = torch.randn(2, 6, 16)
    x2 = x.clone()
    x2[1] *= 1000.0
    assert torch.equal(act_quant(x)[0], act_quant(x2)[0])           # tokens do not influence each other
    q = act_quant(x)
    ints = (q * (127 / x.abs().amax(-1, keepdim=True))).round()
    assert ints.abs().max() <= 128


def test_ste_gradient_is_identity():
    w = torch.randn(16, 16, requires_grad=True)
    weight_quant_ste(w).sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))
    x = torch.randn(3, 16, requires_grad=True)
    (act_quant_ste(x) * torch.arange(16.0)).sum().backward()
    assert torch.equal(x.grad, torch.arange(16.0).expand(3, 16))


def test_bitlinear_matches_manual_and_shares_weight():
    lin = torch.nn.Linear(32, 24, bias=False)
    b = BitLinear.from_linear(lin)
    assert b.weight is lin.weight                                    # no copy of the weight
    x = torch.randn(5, 32)
    manual = act_quant(x) @ weight_quant(lin.weight).T
    assert torch.allclose(b(x), manual, atol=1e-6, rtol=0)
    assert [n for n, _ in b.named_parameters()] == ["weight"]       # no hidden copy
    y = b(x)
    y.sum().backward()
    assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all()


def test_bitlinear_rejects_bias():
    with pytest.raises(ValueError):
        BitLinear.from_linear(torch.nn.Linear(4, 4, bias=True))


def test_bitlinear_bf16_forward_runs():
    b = BitLinear(16, 8).to(torch.bfloat16)
    y = b(torch.randn(2, 16, dtype=torch.bfloat16))
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all()


def test_act_quant_bf16_is_the_fp32_statistics_variant():
    """Deliberate difference from the reference (EX-04): statistics in fp32 on the bf16 values; the reference runs them in bf16."""
    g = torch.Generator().manual_seed(2)
    x = (torch.randn(8, 64, generator=g) * 3).to(torch.bfloat16)
    ours = act_quant(x).to(torch.bfloat16)
    assert torch.equal(ours, act_quant(x.float()).to(torch.bfloat16))
    ref = ref_quant_input(x.clone()).to(torch.bfloat16)
    assert not torch.equal(ours, ref)          # documented difference, not a bug: the K1 path is defined by the fp32 statistics
