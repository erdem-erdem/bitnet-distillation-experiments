"""Exact footprint (E1): bytes by component from tensor shapes, and from the file on disk.

Components: embeddings (tied LM head counted once), attention linears, FFN linears, norms (RMSNorm, q/k norm, SubLN).
Ternary linears are counted at 2 bits per weight or 5 trits per byte, plus one fp32 scale per tensor; everything else at 2 bytes
(16 bit). The whole-model ratio is capped by the 16-bit embeddings.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from scripts.model.convert import SubLNLinear
from scripts.pack.packed_model import PackedBitLinear
from scripts.quant.ternary import BitLinear

BYTES_16 = 2


def _component(name: str) -> str:
    if "embed_tokens" in name or name.startswith("lm_head"):
        return "embeddings"
    if ".self_attn." in name and any(p in name for p in ("q_proj", "k_proj", "v_proj", "o_proj")) and "norm" not in name:
        return "attention"
    if ".mlp." in name and "norm" not in name:
        return "ffn"
    return "norms"


def count_bytes(model: nn.Module, scheme: str = "2bit") -> dict:
    """scheme: '16bit' (everything at 2 bytes, the parent), '2bit' or '5trit' for ternary linears.

    Works on a latent model (BitLinear) or a K2 model (PackedBitLinear). Every parameter is counted once.
    """
    assert scheme in ("16bit", "2bit", "5trit")
    parts = {"embeddings": 0, "attention": 0, "ffn": 0, "norms": 0}
    ternary_weights = 0
    seen: set[int] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, (BitLinear, PackedBitLinear)) and scheme != "16bit":
            n = mod.weight.numel() if isinstance(mod, BitLinear) else mod.out_features * mod.in_features
            per = math.ceil(n / 4) if scheme == "2bit" else math.ceil(n / 5)
            parts[_component(name + ".weight")] += per + 4          # + fp32 scale
            ternary_weights += n
            if isinstance(mod, BitLinear):
                seen.add(mod.weight.data_ptr())
    for name, p in model.named_parameters(remove_duplicate=False):
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        parts[_component(name)] += p.numel() * BYTES_16
    total = sum(parts.values())
    return {"scheme": scheme, "by_component": parts, "total_bytes": total, "ternary_weights": ternary_weights}


def parent_bytes(model: nn.Module) -> dict:
    """The 16-bit parent: counted from a model that has no BitLinear (or with scheme '16bit')."""
    return count_bytes(model, "16bit")


def ternary_layer_ratio(parent: dict, conv: dict) -> float:
    pa = parent["by_component"]["attention"] + parent["by_component"]["ffn"]
    ca = conv["by_component"]["attention"] + conv["by_component"]["ffn"]
    return pa / ca


def whole_model_ratio(parent: dict, conv: dict) -> float:
    return parent["total_bytes"] / conv["total_bytes"]


def save_packed(model: nn.Module, path: Path) -> int:
    """Write the K2 state (packed bytes, scales, 16-bit remainder) as safetensors; return the file size in bytes."""
    from safetensors.torch import save_file

    tensors, seen = {}, set()
    for name, mod in model.named_modules():          # shapes are needed to unpack without the architecture
        if isinstance(mod, PackedBitLinear):
            tensors[f"{name}.shape"] = torch.tensor([mod.out_features, mod.in_features], dtype=torch.int32)
    for k, v in model.state_dict().items():
        if v.data_ptr() in seen:      # tied tensors are stored once
            continue
        seen.add(v.data_ptr())
        tensors[k] = v.detach().to(torch.bfloat16).contiguous() if v.is_floating_point() and not k.endswith(".s") else v.detach().contiguous()
    save_file(tensors, str(path))
    return Path(path).stat().st_size
