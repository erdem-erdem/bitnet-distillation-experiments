"""Qwen3 conversion for BitDistill (paper section 3.1, Eq. 4 and 5): ternary linears and SubLN at two positions.

`convert_qwen3(model, ternary, subln)`:
- ternary: the 7 linears of every block (q, k, v, o, gate, up, down) become `BitLinear`; embeddings, LM head, RMSNorms,
  q_norm and k_norm stay as they are.
- subln: an extra RMSNorm (weight 1, eps from the model config) at the input of `o_proj` (width n_heads*head_dim) and of
  `down_proj` (width intermediate_size), as `SubLNLinear(norm, proj)`.
With both off the model is untouched, so its forward equals the original exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from scripts.quant.ternary import BitLinear, weight_quant

ATTN_LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_LINEARS = ("gate_proj", "up_proj", "down_proj")


class SubLNLinear(nn.Module):
    """norm -> projection. `enabled=False` makes the norm an identity (used by the step-0 equality test)."""

    def __init__(self, norm: nn.Module, proj: nn.Module):
        super().__init__()
        self.norm = norm
        self.proj = proj
        self.enabled = True

    @property
    def in_features(self) -> int:
        return self.proj.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x) if self.enabled else x)


@dataclass
class Placement:
    ternary_paths: list[str] = field(default_factory=list)
    subln_paths: list[str] = field(default_factory=list)
    subln_widths: dict[str, int] = field(default_factory=dict)


def _wrap(linear: nn.Linear, ternary: bool) -> nn.Module:
    return BitLinear.from_linear(linear) if ternary else linear


def convert_qwen3(model: nn.Module, ternary: bool, subln: bool) -> Placement:
    eps = model.config.rms_norm_eps
    placement = Placement()
    for i, layer in enumerate(model.model.layers):
        for parent, names, base in ((layer.self_attn, ATTN_LINEARS, "self_attn"), (layer.mlp, MLP_LINEARS, "mlp")):
            for name in names:
                lin = getattr(parent, name)
                if isinstance(lin, (BitLinear, SubLNLinear)):
                    raise RuntimeError("model already converted")
                new = _wrap(lin, ternary)
                path = f"model.layers.{i}.{base}.{name}"
                if ternary:
                    placement.ternary_paths.append(path)
                if subln and name in ("o_proj", "down_proj"):
                    norm = Qwen3RMSNorm(lin.in_features, eps=eps).to(device=lin.weight.device, dtype=lin.weight.dtype)
                    new = SubLNLinear(norm, new)
                    placement.subln_paths.append(path + ".norm")
                    placement.subln_widths[path + ".norm"] = lin.in_features
                setattr(parent, name, new)
    return placement


def set_subln_enabled(model: nn.Module, enabled: bool) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, SubLNLinear):
            m.enabled = enabled
            n += 1
    return n


def bit_linears(model: nn.Module) -> list[tuple[str, BitLinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, BitLinear)]


def unique_param_count(model: nn.Module) -> int:
    """Parameters counted once by storage (a tied embedding and LM head are one tensor)."""
    seen: dict[int, int] = {}
    for p in model.parameters():
        seen[p.data_ptr()] = p.numel()
    return sum(seen.values())


def count_by_name(model: nn.Module) -> dict[str, int]:
    """Parameters by name, each storage once (first name wins), to assert nothing is hidden or double counted."""
    seen: set[int] = set()
    out: dict[str, int] = {}
    for n, p in model.named_parameters(remove_duplicate=False):
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        out[n] = p.numel()
    return out


def export_state(model: nn.Module, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """State dict for the pack and GGUF paths. Every BitLinear weight is `scale * {-1,0,+1}` (already ternary, so a runtime
    that re-quantises sees the same grid). Names follow HF: `SubLNLinear.proj.weight` becomes `...weight`, and the SubLN norm
    becomes `...o_proj.subln.weight` / `...down_proj.subln.weight`."""
    out: dict[str, torch.Tensor] = {}
    for name, p in model.state_dict().items():
        if name.endswith("_extra_state"):       # BitLinear.mult (PTQ-1), recorded in the pack scale instead
            continue
        key = name
        if ".proj.weight" in name:
            key = name.replace(".proj.weight", ".weight")
        elif name.endswith((".o_proj.norm.weight", ".down_proj.norm.weight")):
            key = name.replace(".norm.weight", ".subln.weight")
        mod_path = name.rsplit(".", 1)[0]
        mod = model.get_submodule(mod_path)
        if isinstance(mod, BitLinear):
            out[key] = weight_quant(p, mod.mult).to(dtype)
        else:
            out[key] = p.detach().to(dtype) if p.is_floating_point() else p.detach().clone()
    return out
