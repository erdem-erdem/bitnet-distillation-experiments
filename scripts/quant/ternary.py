"""Ternary W1.58A8 quantisers, straight-through estimator and BitLinear.

Rules are the BitNet reference (microsoft/BitNet at commit 0b341e58, `utils/convert-hf-to-gguf-bitnet.py`
`weight_quant` and `gpu/model.py` `quant_input`), which realise paper Eq. 1 to 3 (arXiv 2510.13998 p.2-3):

    weight:      s = 1 / mean(|W|).clamp(min=1e-5);  Wq = (W * s).round().clamp(-1, 1);  deq = Wq / s
    activation:  s = 127 / absmax_token(x).clamp(min=1e-5);  xq = (x * s).round().clamp(-128, 127);  deq = xq / s

Choices that change results, all fixed here and pinned by tests:
- statistics and rounding in fp32; `round` is half-to-even (`torch.round`), the reference's mode;
- multiply by `s` then divide by `s` (not the reciprocal-free form), as the reference does;
- epsilon is a clamp of the mean / absmax at 1e-5 (the paper writes `+ eps`; the reference clamps; they agree except below 1e-5);
- the scale is detached: gradients flow only through the straight-through path (deq = x + (deq - x).detach()).
With a detached scale no activation is clipped (absmax guarantees |xq| <= 127), so the activation gradient is the identity everywhere;
for weights the clip to [-1, 1] never changes the gradient either (straight-through ignores the clip by design).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

EPS_W = 1e-5   # reference: weight.abs().mean().clamp(min=1e-5)
EPS_A = 1e-5   # reference: input.abs().max(dim=-1).values.clamp(min=1e-5)
ACT_MIN, ACT_MAX = -128, 127


def weight_quant_parts(w: torch.Tensor, mult: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (ternary values in fp32, s) with s = 1 / (mean|W| * mult) (fp32 scalar); deq = ternary / s.
    `mult` is 1.0 everywhere except PTQ-1, which calibrates one scalar per tensor (SPEC 7.4); at 1.0 the result is the reference rule."""
    wf = w.float()
    m = wf.abs().mean().clamp(min=EPS_W)
    if mult != 1.0:
        m = m * mult
    s = 1.0 / m
    q = (wf * s).round().clamp(-1, 1)
    return q, s


def weight_deq(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The single place that turns ternary values into the weight actually multiplied (fp32)."""
    return q / s


def weight_quant(w: torch.Tensor, mult: float = 1.0) -> torch.Tensor:
    """Fake-quantised weight in fp32, equal bit for bit to the BitNet reference `weight_quant` (before the dtype cast)."""
    q, s = weight_quant_parts(w, mult)
    return weight_deq(q, s)


def act_quant_parts(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token (last dim) absmax INT8: returns (integer values in fp32, s) with s of shape [..., 1]."""
    xf = x.float()
    s = 127.0 / xf.abs().amax(dim=-1, keepdim=True).clamp(min=EPS_A)
    q = (xf * s).round().clamp(ACT_MIN, ACT_MAX)
    return q, s


def act_quant(x: torch.Tensor) -> torch.Tensor:
    q, s = act_quant_parts(x)
    return q / s


class _WeightSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, mult):
        return weight_quant(w, mult).to(w.dtype)

    @staticmethod
    def backward(ctx, g):
        return g, None


class _ActSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return act_quant(x).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        return g


def weight_quant_ste(w: torch.Tensor, mult: float = 1.0) -> torch.Tensor:
    return _WeightSTE.apply(w, mult)


def act_quant_ste(x: torch.Tensor) -> torch.Tensor:
    return _ActSTE.apply(x)


def ternary_matmul(x: torch.Tensor, wq: torch.Tensor) -> torch.Tensor:
    """The forward shared by K1 (fake-quant) and K2 (packed): activation fake-quant, then the matmul with the dequantised weight."""
    xq = act_quant_ste(x)
    return F.linear(xq, wq.to(xq.dtype) if xq.dtype != wq.dtype else wq)


class BitLinear(nn.Linear):
    """A bias-free (Qwen3 has no linear bias) linear layer with fake-quant forward.

    The latent weight stays in the parameter (fp32 during training). Nothing but the parameter is kept: the quantised weight is
    recomputed in every forward, so no hidden copy of the weight exists.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.mult = 1.0   # PTQ-1 scale multiplier; 1.0 for every trained arm

    @classmethod
    def from_linear(cls, lin: nn.Linear) -> "BitLinear":
        if lin.bias is not None:
            raise ValueError("Qwen3 linears have no bias; refusing to drop one silently")
        new = cls(lin.in_features, lin.out_features, bias=False, device=lin.weight.device, dtype=lin.weight.dtype)
        new.weight = lin.weight  # same Parameter object: no copy
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ternary_matmul(x, weight_quant_ste(self.weight, self.mult))

    def get_extra_state(self) -> dict:
        return {"mult": self.mult}

    def set_extra_state(self, state: dict) -> None:
        self.mult = float(state["mult"])

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, ternary=W1.58 act=int8-per-token"
