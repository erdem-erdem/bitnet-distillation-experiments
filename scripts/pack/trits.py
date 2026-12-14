"""Exact packers for ternary tensors: 2 bits per weight (4 per byte) and 5 trits per byte (1.6 bits per weight).

Input and output are integer tensors with values in {-1, 0, +1}. Both pad the flat tensor to a whole number of bytes;
`unpack_*` needs the original element count (`numel`) to strip the padding. Round trips are exact.
"""
from __future__ import annotations

import torch


def _check_ternary(t: torch.Tensor) -> None:
    if t.numel() and (t.min() < -1 or t.max() > 1 or (t != t.round()).any()):
        raise ValueError("values must be in {-1, 0, +1}")


def pack_2bit(t: torch.Tensor) -> torch.Tensor:
    _check_ternary(t)
    codes = (t.flatten().to(torch.int16) + 1).to(torch.uint8)           # {-1,0,1} -> {0,1,2}
    pad = (-codes.numel()) % 4
    if pad:
        codes = torch.cat([codes, codes.new_zeros(pad)])
    c = codes.view(-1, 4)
    return (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).contiguous()


def unpack_2bit(packed: torch.Tensor, numel: int) -> torch.Tensor:
    b = packed.to(torch.uint8)
    codes = torch.stack([b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3], dim=1).flatten()[:numel]
    return codes.to(torch.int8) - 1


_POW3 = (1, 3, 9, 27, 81)


def pack_5trit(t: torch.Tensor) -> torch.Tensor:
    _check_ternary(t)
    codes = (t.flatten().to(torch.int16) + 1)
    pad = (-codes.numel()) % 5
    if pad:
        codes = torch.cat([codes, codes.new_zeros(pad)])
    c = codes.view(-1, 5)
    out = sum(c[:, i] * _POW3[i] for i in range(5))
    return out.to(torch.uint8).contiguous()                              # max 242 < 256


def unpack_5trit(packed: torch.Tensor, numel: int) -> torch.Tensor:
    b = packed.to(torch.int16)
    cols = [(b // _POW3[i]) % 3 for i in range(5)]
    return (torch.stack(cols, dim=1).flatten()[:numel] - 1).to(torch.int8)
