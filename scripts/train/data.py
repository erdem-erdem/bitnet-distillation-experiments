"""Data for Stage 2 (token list) and Stage 3 (MNLI, label-token framing).

Determinism: the batch for a step is a pure function of (seed, step, global batch size); it does not depend on the number of
cards (a rank takes a slice of the global batch), so a resume or a 1-card versus 2-card run sees the same data.

MNLI framing (paper does not state it; Eq. 14 is a token-level cross-entropy and evaluation is generation-based, so we use label
tokens, no classification head): the prompt below, the model predicts one label word; logits are read at the last prompt token.
Label words are single tokens in the Qwen3 vocabulary (checked by `label_token_ids`).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

LABEL_WORDS = (" yes", " maybe", " no")          # GLUE MNLI label ids 0 entailment, 1 neutral, 2 contradiction
PROMPT = "Premise: {premise}\nHypothesis: {hypothesis}\nDoes the premise entail the hypothesis? Answer (yes, maybe, no):"


def mnli_prompt(premise: str, hypothesis: str) -> str:
    return PROMPT.format(premise=premise.strip(), hypothesis=hypothesis.strip())


def label_token_ids(encode: Callable[[str], list[int]]) -> list[int]:
    ids = []
    for w in LABEL_WORDS:
        t = encode(w)
        if len(t) != 1:
            raise ValueError(f"label word {w!r} is not a single token: {t}")
        ids.append(t[0])
    if len(set(ids)) != 3:
        raise ValueError("label tokens are not distinct")
    return ids


@dataclass
class Example:
    ids: list[int]
    label: int


def encode_mnli(encode: Callable[[str], list[int]], rows: Sequence[dict], max_len: int = 512) -> tuple[list[Example], int]:
    """Return (examples, number truncated). Truncation keeps the end of the prompt (the question and the answer cue)."""
    out, truncated = [], 0
    for r in rows:
        ids = encode(mnli_prompt(r["premise"], r["hypothesis"]))
        if len(ids) > max_len:
            ids = ids[-max_len:]
            truncated += 1
        out.append(Example(ids, int(r["label"])))
    return out, truncated


def collate(examples: Sequence[Example], label_ids: Sequence[int], pad_id: int) -> dict[str, torch.Tensor]:
    """Right padding; `last_idx` points at the last real token (the position whose logits predict the label word)."""
    n = max(len(e.ids) for e in examples)
    ids = torch.full((len(examples), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(examples), n), dtype=torch.bool)
    for i, e in enumerate(examples):
        ids[i, : len(e.ids)] = torch.tensor(e.ids)
        mask[i, : len(e.ids)] = True
    last = mask.sum(1) - 1
    targets = torch.tensor([label_ids[e.label] for e in examples])
    return {"input_ids": ids, "attention_mask": mask, "last_idx": last, "target_token": targets,
            "label": torch.tensor([e.label for e in examples])}


class StepSampler:
    """Epoch-wise permutations of `n` items from a seed; `indices(step)` is the global batch of that step."""

    def __init__(self, n: int, global_batch: int, seed: int):
        self.n, self.gb, self.seed = n, global_batch, seed
        self.steps_per_epoch = n // global_batch            # the last partial batch of an epoch is dropped
        if self.steps_per_epoch == 0:
            raise ValueError("global batch larger than the data")

    def _perm(self, epoch: int) -> np.ndarray:
        if getattr(self, "_cached_epoch", None) != epoch:          # a 400k to 1M permutation is not recomputed at every step
            self._cached_epoch = epoch
            self._cached_perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
        return self._cached_perm

    def indices(self, step: int) -> np.ndarray:
        epoch, k = divmod(step, self.steps_per_epoch)
        return self._perm(epoch)[k * self.gb:(k + 1) * self.gb]

    def total_steps(self, epochs: int) -> int:
        return self.steps_per_epoch * epochs


def rank_slice(indices: np.ndarray, rank: int, world: int) -> np.ndarray:
    if len(indices) % world:
        raise ValueError("global batch not divisible by world size")
    per = len(indices) // world
    return indices[rank * per:(rank + 1) * per]


class TokenFile:
    """Flat uint32 token stream on disk, cut into non-overlapping sequences of `seq_len` tokens."""

    def __init__(self, path: Path, seq_len: int):
        self.arr = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len
        self.n = len(self.arr) // seq_len

    def get(self, idx: np.ndarray) -> torch.Tensor:
        out = np.stack([self.arr[i * self.seq_len:(i + 1) * self.seq_len] for i in idx]).astype(np.int64)
        return torch.from_numpy(out)


def write_token_file(path: Path, chunks, manifest_path: Path | None = None, meta: dict | None = None) -> dict:
    """Write an iterable of token-id arrays to `path` (uint32) and return the manifest (token count, sha256)."""
    h = hashlib.sha256()
    total = 0
    with open(path, "wb") as f:
        for c in chunks:
            a = np.asarray(c, dtype=np.uint32)
            b = a.tobytes()
            f.write(b)
            h.update(b)
            total += len(a)
    man = {"file": Path(path).name, "tokens": total, "sha256": h.hexdigest(), **(meta or {})}
    if manifest_path:
        manifest_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man
