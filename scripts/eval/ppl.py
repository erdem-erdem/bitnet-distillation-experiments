"""Perplexity on fixed windows (SPEC 7.1, 7.2): non-overlapping windows of `window` tokens, no BOS (Qwen3 has none),
the same windows for every arm and, through `windows_to_file`, for the llama.cpp perplexity of E3.

Per-window mean NLL is returned so the paired bootstrap runs over windows. Perplexity = exp(mean of per-token NLL), computed from the
token-weighted mean, not from the mean of window perplexities.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from scripts.train.loop import autocast_ctx
from scripts.train.stage2 import chunked_lm_loss


def make_windows(token_ids: np.ndarray, window: int) -> np.ndarray:
    n = len(token_ids) // window
    return np.asarray(token_ids[: n * window]).reshape(n, window).astype(np.int64)


def windows_to_file(windows: np.ndarray, path) -> None:
    np.save(path, windows)


@torch.no_grad()
def window_nll(model: nn.Module, windows: np.ndarray, device: torch.device, batch_size: int = 8, precision: str = "bf16") -> np.ndarray:
    """Mean NLL per predicted token for every window (predicts tokens 1..window-1 from the previous ones)."""
    model.to(device).eval()
    ac = autocast_ctx(device, precision)
    out = np.zeros(len(windows), dtype=np.float64)
    for i in range(0, len(windows), batch_size):
        ids = torch.from_numpy(windows[i:i + batch_size]).to(device)
        with ac:
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
            for j in range(ids.shape[0]):                    # per-window loss, chunked head
                out[i + j] = float(chunked_lm_loss(h[j], model.lm_head.weight, ids[j, 1:], chunk=2048))
    return out


def perplexity(nll_per_window: np.ndarray) -> float:
    """Windows have equal length, so the token-weighted mean equals the plain mean of window NLL."""
    return math.exp(float(np.mean(nll_per_window)))
