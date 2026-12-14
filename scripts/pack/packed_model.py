"""K2 path: ternary weights stored packed (2 bits), unpacked one layer at a time to a dense matrix, then the same
activation quantiser and matmul as the fake-quant path (K1). Only the packed bytes stay resident.

K2 time is an upper bound on a real ternary runtime (the unpack is extra work); it is never written as "ternary is slower".
"""
from __future__ import annotations

import torch
from torch import nn

from scripts.model.convert import SubLNLinear, bit_linears
from scripts.pack.trits import pack_2bit, unpack_2bit
from scripts.quant.ternary import BitLinear, ternary_matmul, weight_deq, weight_quant_parts


class PackedBitLinear(nn.Module):
    def __init__(self, packed: torch.Tensor, s: torch.Tensor, out_features: int, in_features: int):
        super().__init__()
        self.register_buffer("packed", packed, persistent=True)
        self.register_buffer("s", s.reshape(()).float(), persistent=True)   # s = 1 / mean|W|, fp32
        self.out_features, self.in_features = out_features, in_features

    @classmethod
    def from_bitlinear(cls, m: BitLinear) -> "PackedBitLinear":
        q, s = weight_quant_parts(m.weight.detach(), m.mult)
        return cls(pack_2bit(q.to(torch.int8)), s, m.out_features, m.in_features)

    def dense_weight(self) -> torch.Tensor:
        q = unpack_2bit(self.packed, self.out_features * self.in_features).view(self.out_features, self.in_features)
        return weight_deq(q.float(), self.s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ternary_matmul(x, self.dense_weight())                       # unpacked per call, freed after use


def to_k2(model: nn.Module) -> nn.Module:
    """Replace every BitLinear by its packed version in place and drop the latent weights. Returns the model."""
    for name, mod in bit_linears(model):
        parent_path, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_path)
        packed = PackedBitLinear.from_bitlinear(mod)
        if isinstance(parent, SubLNLinear) and leaf == "proj":
            parent.proj = packed
        else:
            setattr(parent, leaf, packed)
    return model


def packed_modules(model: nn.Module) -> list[tuple[str, PackedBitLinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, PackedBitLinear)]
