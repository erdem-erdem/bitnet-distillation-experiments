"""MNLI evaluation with label tokens: the prediction is the argmax over the three label words at the last prompt token.

Returns per-item vectors (correct, loss) for the paired bootstrap. Items are sorted by length into batches for speed; results are
returned in the original order, and batch composition does not change an item's prediction beyond bf16 batching noise (which the
noise-floor re-evaluation measures by passing a different `batch_size` / `order_seed`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scripts.train.data import Example, collate
from scripts.train.loop import autocast_ctx
from scripts.train.stage3 import answer_logits


@torch.no_grad()
def evaluate_mnli(model: nn.Module, examples: list[Example], label_ids, pad_id: int, device: torch.device,
                  batch_size: int = 64, precision: str = "bf16", order_seed: int | None = None) -> dict[str, np.ndarray]:
    model.to(device).eval()
    ac = autocast_ctx(device, precision)
    n = len(examples)
    if order_seed is None:
        order = np.argsort([len(e.ids) for e in examples], kind="stable")
    else:
        order = np.random.default_rng(order_seed).permutation(n)
    correct = np.zeros(n, dtype=np.int8)
    correct_free = np.zeros(n, dtype=np.int8)       # unrestricted argmax over the whole vocabulary (closer to greedy generation)
    is_label = np.zeros(n, dtype=np.int8)           # the unrestricted answer is one of the three label tokens
    loss = np.zeros(n, dtype=np.float32)
    pred = np.zeros(n, dtype=np.int8)
    lab = torch.tensor(list(label_ids), device=device)
    for i in range(0, n, batch_size):
        ix = order[i:i + batch_size]
        batch = collate([examples[j] for j in ix], label_ids, pad_id)
        with ac:
            logits = answer_logits(model, batch, device).float()
        three = logits[:, lab]
        y = batch["label"].to(device)
        p = three.argmax(-1)
        free = logits.argmax(-1)
        correct_free[ix] = (free == batch["target_token"].to(device)).cpu().numpy()
        is_label[ix] = torch.isin(free, lab).cpu().numpy()
        correct[ix] = (p == y).cpu().numpy()
        pred[ix] = p.cpu().numpy()
        loss[ix] = F.cross_entropy(logits, batch["target_token"].to(device), reduction="none").cpu().numpy()
    return {"correct": correct, "correct_unrestricted": correct_free, "label_share": float(is_label.mean()), "pred": pred, "loss": loss,
            "accuracy": float(correct.mean()), "accuracy_unrestricted": float(correct_free.mean())}
