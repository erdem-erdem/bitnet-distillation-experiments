"""Decontamination scan (SPEC 7.7): 13-gram overlap and containment of evaluation items in training text.

Normalisation: lower-case, alphanumeric word tokens. An evaluation item with at least `n` words is flagged when any of its n-grams
occurs in the training text; an item shorter than `n` words is flagged when its whole word sequence occurs in a document (containment,
because a long document and a short item never reach a high Jaccard score). Items shorter than `min_short` words are not scanned at all:
a one- or two-word item (a WikiText heading such as "Gameplay") occurs in almost every document and would discard the whole corpus without
showing any leakage; their number is reported (`unscanned`). The scan works on the exact text that the Stage-2 tokens came from
(documents), before tokenisation.
"""
from __future__ import annotations

import re
from typing import Iterable

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def ngrams(ws: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


class EvalIndex:
    """Index of the evaluation items: n-gram hashes for long items, word tuples for short ones."""

    def __init__(self, items: dict[str, list[str]], n: int = 13, min_short: int = 8):
        self.n = n
        self.min_short = min_short
        self.unscanned: dict[str, int] = {name: 0 for name in items}
        self.items = items                                   # set name -> texts
        self.gram_owner: dict[int, list[tuple[str, int]]] = {}
        self.short: dict[tuple[str, ...], list[tuple[str, int]]] = {}
        for name, texts in items.items():
            for k, t in enumerate(texts):
                ws = words(t)
                if len(ws) >= n:
                    for g in ngrams(ws, n):
                        self.gram_owner.setdefault(hash(g), []).append((name, k))
                elif len(ws) >= min_short:
                    self.short.setdefault(tuple(ws), []).append((name, k))
                else:
                    self.unscanned[name] += 1
        self.max_short = max((len(k) for k in self.short), default=0)

    def hits(self, doc: str) -> set[tuple[str, int]]:
        ws = words(doc)
        found: set[tuple[str, int]] = set()
        for g in ngrams(ws, self.n):
            for o in self.gram_owner.get(hash(g), ()):
                found.add(o)
        for L in range(self.min_short, min(self.max_short, self.n - 1) + 1):
            for i in range(len(ws) - L + 1):
                for o in self.short.get(tuple(ws[i:i + L]), ()):
                    found.add(o)
        return found


def scan_documents(docs: Iterable[str], index: EvalIndex) -> tuple[list[bool], dict[str, set[int]]]:
    """Return (keep flag per document, eval items hit per set). A document with any hit is dropped from Stage 2."""
    keep: list[bool] = []
    hit_items: dict[str, set[int]] = {name: set() for name in index.items}
    for d in docs:
        h = index.hits(d)
        keep.append(not h)
        for name, k in h:
            hit_items[name].add(k)
    return keep, hit_items


def rates(hit_items: dict[str, set[int]], items: dict[str, list[str]]) -> dict[str, dict]:
    return {n: {"items": len(items[n]), "hit": len(h), "rate": len(h) / max(1, len(items[n]))} for n, h in hit_items.items()}


def rates_with_unscanned(hit_items, items, index: "EvalIndex") -> dict[str, dict]:
    out = rates(hit_items, items)
    for n in out:
        out[n]["unscanned_too_short"] = index.unscanned[n]
    return out
