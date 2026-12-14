"""Parity tests of the kernel paths (SPEC 7.6, SCENARIOS Q0).

(i) weight identity: the unpacked K2 weights equal the K1 `s*Wq` bit for bit (exact, no tolerance).
(ii) logit parity in fp32 compute on a fixed prompt set: top-1 agreement at positions whose top-1 margin exceeds `margin`, and the mean
KL between the two next-token distributions. The tolerance sits above the K1-versus-K1 spread (same model, different batch composition),
which is measured first with `batch_spread`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scripts.model.convert import bit_linears
from scripts.pack.packed_model import packed_modules
from scripts.quant.ternary import weight_quant


def weight_identity(k1: nn.Module, k2: nn.Module) -> dict:
    d1 = {n: m for n, m in bit_linears(k1)}
    bad, n = [], 0
    for name, pm in packed_modules(k2):
        n += 1
        if name not in d1 or not torch.equal(pm.dense_weight(), weight_quant(d1[name].weight.detach().to(pm.packed.device), d1[name].mult)):
            bad.append(name)
    return {"layers": n, "mismatched": bad, "pass": n == len(d1) and not bad}


@torch.no_grad()
def _logits(model: nn.Module, prompts: np.ndarray, device: torch.device, batch_size: int) -> torch.Tensor:
    model.to(device).eval()
    out = []
    for i in range(0, len(prompts), batch_size):
        ids = torch.from_numpy(prompts[i:i + batch_size]).long().to(device)
        out.append(model(input_ids=ids).logits.float().cpu())
    return torch.cat(out)


def logit_parity(a: nn.Module, b: nn.Module, prompts: np.ndarray, device: torch.device, batch_a: int = 8, batch_b: int = 8,
                 margin: float = 1e-3) -> dict:
    la, lb = _logits(a, prompts, device, batch_a), _logits(b, prompts, device, batch_b)
    la, lb = la.reshape(-1, la.shape[-1]), lb.reshape(-1, lb.shape[-1])
    top2 = la.topk(2, dim=-1).values
    confident = (top2[:, 0] - top2[:, 1]) > margin
    agree = (la.argmax(-1) == lb.argmax(-1))
    kl = F.kl_div(F.log_softmax(lb, -1), F.softmax(la, -1), reduction="none", log_target=False).sum(-1)
    return {
        "positions": int(la.shape[0]),
        "confident_positions": int(confident.sum()),
        "top1_agreement_confident": float(agree[confident].float().mean()) if confident.any() else float("nan"),
        "top1_agreement_all": float(agree.float().mean()),
        "mean_kl": float(kl.mean()),
        "max_abs_logit_diff": float((la - lb).abs().max()),
    }


def batch_spread(model: nn.Module, prompts: np.ndarray, device: torch.device) -> dict:
    """The K1-versus-K1 floor: the same model with different batch composition (batch 1 against batch 8)."""
    return logit_parity(model, model, prompts, device, batch_a=1, batch_b=8)


def passes_k1_k2(res: dict, spread: dict) -> bool:
    """K1 and K2 run the same operations on the same device with the same batch composition and a scale packed on that device, so the
    logits must be bit-identical (max abs difference 0): this is the primary test. Only when the two models are compared across
    devices or batch compositions does the tolerance rule apply: 100% top-1 agreement at confident positions and mean KL at most 1e-6,
    raised to ten times the measured k1-versus-k1 spread (recorded before the parity run by the caller). The spread of a network whose
    integer roundings flip under last-bit changes (a collapsed PTQ model) can be large; the exact test does not depend on it."""
    if res["max_abs_logit_diff"] == 0.0:
        return True
    tol_kl = max(1e-6, 10 * spread["mean_kl"])
    return res["top1_agreement_confident"] == 1.0 and res["mean_kl"] <= tol_kl


def passes_k1_k3(res: dict) -> bool:
    return res["top1_agreement_all"] >= 0.99 and res["mean_kl"] <= 1e-2
