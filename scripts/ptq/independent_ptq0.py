"""PTQ-0 written a second time, on purpose, without importing `scripts.quant` (SPEC section 3, step-0 test 1).

It applies the same reference rule through a different code path: numpy float32 arithmetic and `np.rint` (half to even), plain
`nn.Linear` layers holding the already-dequantised weights, and a forward pre-hook that fake-quantises the input per token. If the
BitLinear model and this one disagree, one of them has a bug; if they share a bug in `scripts.quant`, this path does not.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _weight(w: torch.Tensor) -> torch.Tensor:
    a = w.detach().cpu().float().numpy().astype(np.float32)
    s = np.float32(1.0) / np.maximum(np.abs(a).mean(dtype=np.float32), np.float32(1e-5))
    q = np.clip(np.rint(a * s), -1, 1)
    return torch.from_numpy((q / s).astype(np.float32)).to(w.device)


def _act_hook(_m, args):
    x = args[0]
    a = x.detach().cpu().float().numpy().astype(np.float32)
    s = np.float32(127.0) / np.maximum(np.abs(a).max(axis=-1, keepdims=True), np.float32(1e-5))
    q = np.clip(np.rint(a * s), -128, 127)
    return (torch.from_numpy((q / s).astype(np.float32)).to(x.device).to(x.dtype),) + tuple(args[1:])


def independent_ptq0(model_fp: nn.Module) -> nn.Module:
    """Return a deep copy of the 16-bit model with PTQ-0 applied by the independent path."""
    m = copy.deepcopy(model_fp)
    for name, mod in list(m.named_modules()):
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS:
            mod.weight.data = _weight(mod.weight).to(mod.weight.dtype)
            mod.register_forward_pre_hook(_act_hook)
    return m
