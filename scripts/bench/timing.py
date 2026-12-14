"""Efficiency harness (SPEC 7.6): memory, time to first token, prefill and decode throughput, energy per token, by kernel path.

Protocol: both timed models eager (no CUDA graphs, no torch.compile), the same HF dynamic KV cache, greedy decoding of a fixed number of
tokens on a fixed prompt tensor, warm-up before timing, CUDA events and one synchronisation per measured region. Order across repeats is
alternated (ABBA) by `abba_order`. K2 keeps only packed weights resident and unpacks one layer at a time (scripts/pack), so its time is an
upper bound for a ternary runtime and a slowdown is never written as "ternary is slower".
Energy is the NVML total-energy counter delta over the timed region with the idle-power baseline subtracted per cell; GPU board only.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

import torch
from torch import nn


def abba_order(n_repeats: int, a: str = "A", b: str = "B") -> list[str]:
    """A B B A A B B A ... so that thermal drift and clock state cancel across the two paths."""
    out = []
    for i in range(n_repeats):
        out += [a, b] if i % 2 == 0 else [b, a]
    return out[: 2 * n_repeats]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class Cell:
    ttft_ms: float
    prefill_tok_s: float
    decode_tok_s: float
    peak_mem_bytes: int
    energy_j: float | None = None
    tokens: int = 0
    extra: dict = field(default_factory=dict)


@torch.no_grad()
def run_cell(model: nn.Module, prompt: torch.Tensor, gen_tokens: int, device: torch.device, precision: str = "bf16",
             energy=None, other_resident_bytes: int = 0) -> Cell:
    """prompt: [batch, ctx] token ids on `device`. One timed prefill and `gen_tokens - 1` decode steps after the first token.
    `other_resident_bytes`: weights of a second model that stays on the card (the ABBA design keeps both resident); it is subtracted from the
    peak so the row reports this model's own memory. Prefill keeps only the last position's logits (`logits_to_keep=1`): the full
    [batch, ctx, vocab] tensor would dominate the peak and add the same LM-head work to both paths."""
    model.eval()
    ac = torch.autocast(device.type, dtype=torch.bfloat16) if precision == "bf16" else torch.autocast(device.type, enabled=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    if energy is not None:
        energy.start()
    t0 = time.perf_counter()
    with ac:
        out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    _sync(device)
    t1 = time.perf_counter()
    past = out.past_key_values
    for _ in range(gen_tokens - 1):
        with ac:
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    _sync(device)
    t2 = time.perf_counter()
    e = energy.stop() if energy is not None else None
    b, ctx = prompt.shape
    peak = int(torch.cuda.max_memory_allocated(device)) - other_resident_bytes if device.type == "cuda" else 0
    return Cell(ttft_ms=(t1 - t0) * 1e3, prefill_tok_s=b * ctx / (t1 - t0),
                decode_tok_s=(b * (gen_tokens - 1) / (t2 - t1)) if gen_tokens > 1 else float("nan"),
                peak_mem_bytes=peak, energy_j=e, tokens=b * gen_tokens)


def summarize(cells: list[Cell]) -> dict:
    def med(xs):
        return statistics.median(xs)

    def spread(xs):
        return (max(xs) - min(xs)) if len(xs) > 1 else 0.0

    out = {}
    for f in ("ttft_ms", "prefill_tok_s", "decode_tok_s", "peak_mem_bytes"):
        v = [getattr(c, f) for c in cells]
        out[f] = {"median": med(v), "spread": spread(v), "n": len(v)}
    if all(c.energy_j is not None for c in cells):
        v = [c.energy_j / c.tokens for c in cells]
        out["energy_j_per_token"] = {"median": med(v), "spread": spread(v), "n": len(v)}
    return out


def resident_weight_bytes(model: nn.Module) -> int:
    """Bytes of parameters and buffers held by the model (the packed uint8 buffers count, the latent weights do not exist in K2)."""
    seen: set[int] = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total
