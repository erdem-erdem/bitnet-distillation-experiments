"""Post-training ternarization arms (SPEC 7.4).

PTQ-0: per-tensor absmean scale, round to {-1,0,+1}, per-token INT8 activations, no data. It is the model of B1 at step 0.
PTQ-1: the same grid and activations; one scalar per tensor (`BitLinear.mult`, a multiplier of the absmean) chosen to minimise
the output error of that layer on calibration data. The grid of multipliers is fixed here, before any result: 25 values,
geometric between 0.5 and 2.0 (it includes 1.0, i.e. PTQ-0). The objective is the layer's mean squared output error against its 16-bit
output on the same (16-bit model) inputs; it never sees a reported metric.

PTQ-1 is a minimal, one-parameter-per-tensor calibration by design (it matches the per-tensor scale the runtime needs). Reports give,
per layer, the chosen multiplier (the ratio s_PTQ1/s_PTQ0 of the dequantisation scale) and the fraction of weights whose ternary value
differs from PTQ-0.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts.model.convert import bit_linears, convert_qwen3
from scripts.quant.ternary import act_quant, weight_quant, weight_quant_parts

GRID = tuple(float(x) for x in np.geomspace(0.5, 2.0, 25))
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def ptq0(model: nn.Module) -> nn.Module:
    """Convert in place: 7 linears per block become BitLinear with the absmean rule (latent weights = the 16-bit weights)."""
    convert_qwen3(model, ternary=True, subln=False)
    return model


def _target_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in TARGETS]


@torch.no_grad()
def ptq1(model: nn.Module, calib_batches, device: torch.device, grid=GRID, precision: str = "bf16") -> dict[str, dict]:
    """Calibrate on the 16-bit model, then convert in place with the chosen multipliers. `calib_batches`: iterable of dicts with
    `input_ids` and `attention_mask`. Returns per-layer {mult, err (per grid value), frac_changed}."""
    model.to(device).eval()
    layers = _target_linears(model)
    err = {n: torch.zeros(len(grid), dtype=torch.float64, device=device) for n, _ in layers}
    handles = []

    def make(name, lin):
        def hook(_m, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            y = out.reshape(-1, out.shape[-1]).float()
            xq = act_quant(x)
            w = lin.weight.float()
            for gi, g in enumerate(grid):
                q, s = weight_quant_parts(w, g)
                yq = xq @ (q / s).T
                err[name][gi] += ((y - yq) ** 2).sum().double()
        return hook

    for n, lin in layers:
        handles.append(lin.register_forward_hook(make(n, lin)))
    ac = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if precision == "bf16" else torch.autocast(device.type, enabled=False)
    for b in calib_batches:
        with ac:
            model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device).long())
    for h in handles:
        h.remove()
    ptq0(model)
    report = {}
    for n, bl in bit_linears(model):
        e = err[n].cpu().numpy()
        gi = int(np.argmin(e))                       # the first minimum if tied: deterministic
        bl.mult = float(grid[gi])
        q1, _ = weight_quant_parts(bl.weight.detach(), bl.mult)
        q0, _ = weight_quant_parts(bl.weight.detach(), 1.0)
        report[n] = {"mult": bl.mult, "err_at_1": float(e[int(np.argmin(np.abs(np.array(grid) - 1.0)))]),
                     "err_best": float(e[gi]), "frac_changed": float((q1 != q0).float().mean())}
    return report


def layer_output_error(model_fp: nn.Module, model_q: nn.Module, batches, device: torch.device) -> dict[str, float]:
    """Mean squared error of every converted layer's output against the 16-bit model on the same input ids (graded measure)."""
    out: dict[str, list[torch.Tensor]] = {}
    fp_out: dict[str, torch.Tensor] = {}
    handles = []
    q_names = {n for n, _ in bit_linears(model_q)}

    def mk_fp(n):
        def h(_m, _i, o):
            fp_out[n] = o.detach().float()
        return h

    def mk_q(n):
        def h(_m, _i, o):
            out.setdefault(n, []).append(((o.detach().float() - fp_out[n]) ** 2).mean())
        return h

    for n, m in model_fp.named_modules():
        if n in q_names:
            handles.append(m.register_forward_hook(mk_fp(n)))
    for n, m in model_q.named_modules():
        if n in q_names:
            handles.append(m.register_forward_hook(mk_q(n)))
    with torch.no_grad():
        for b in batches:
            ids, mask = b["input_ids"].to(device), b["attention_mask"].to(device).long()
            model_fp(input_ids=ids, attention_mask=mask)
            model_q(input_ids=ids, attention_mask=mask)
    for h in handles:
        h.remove()
    return {n: float(torch.stack(v).mean()) for n, v in out.items()}
