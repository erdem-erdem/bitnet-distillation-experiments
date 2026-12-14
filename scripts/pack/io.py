"""Read a packed K2 file back into an HF-style export state: every ternary linear as `scale * {-1,0,+1}` (fp32), the rest as stored.

Used locally to turn the pulled-back B2 packed checkpoint (about 0.4 GB) into the input of the GGUF export (`scripts/gguf`) and of the
k1-versus-k3 parity, without the training machine.
"""
from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts.pack.trits import unpack_2bit
from scripts.quant.ternary import weight_deq


def load_packed_export(path: Path) -> dict[str, torch.Tensor]:
    raw = load_file(str(path))
    out: dict[str, torch.Tensor] = {}
    for key, val in raw.items():
        if key.endswith(".shape"):
            continue
        if key.endswith(".packed"):
            prefix = key[: -len(".packed")]
            o, i = (int(x) for x in raw[prefix + ".shape"])
            q = unpack_2bit(val, o * i).view(o, i).float()
            name = prefix.replace(".proj", "") + ".weight"
            out[name] = weight_deq(q, raw[prefix + ".s"].float())
        elif key.endswith(".s"):
            continue
        elif key.endswith((".o_proj.norm.weight", ".down_proj.norm.weight")):
            out[key.replace(".norm.weight", ".subln.weight")] = val
        else:
            out[key] = val
    return out
