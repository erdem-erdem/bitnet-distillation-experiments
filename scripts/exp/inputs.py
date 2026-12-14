"""Inputs (P1): MNLI examples, perplexity windows, calibration batches, the Stage-2 token list with its decontamination scan.

Everything is pinned in configs/models.yaml. Network is needed (marker `net` for tests). Outputs go under data/ (git-ignored) with a
manifest that carries counts and sha256.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.common.config import load
from scripts.common.paths import DATA
from scripts.eval.decontam import EvalIndex, rates_with_unscanned, scan_documents
from scripts.train import data as D


def tokenizer(model_key: str = "q3-0p6b"):
    from transformers import AutoTokenizer

    m = load("models.yaml")[model_key]
    return AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])


def encode_fn(tok):
    return lambda s: tok.encode(s, add_special_tokens=False)


def load_mnli(split: str):
    from datasets import load_dataset

    cfg = load("models.yaml")["datasets"]["glue"]
    ds = load_dataset(cfg["repo"], "mnli", split=split, revision=cfg["revision"])
    exp = load("tasks.yaml")["mnli"]["expected_n"]
    if split in exp and len(ds) != exp[split]:
        raise AssertionError(f"MNLI {split}: {len(ds)} rows, expected {exp[split]}")
    return [dict(premise=r["premise"], hypothesis=r["hypothesis"], label=r["label"]) for r in ds]


def mnli_examples(tok, split: str, max_len: int | None = None):
    max_len = max_len or load("recipe.yaml")["stage3_common"]["max_len"]["value"]     # one source for the paper's 512
    rows = load_mnli(split)
    ex, trunc = D.encode_mnli(encode_fn(tok), rows, max_len)
    return ex, trunc, rows


def wikitext_test_text() -> str:
    from datasets import load_dataset

    cfg = load("models.yaml")["datasets"]["wikitext"]
    ds = load_dataset(cfg["repo"], "wikitext-2-raw-v1", split="test", revision=cfg["revision"])
    return "\n\n".join(ds["text"])


def c4_docs(n_docs: int, train: bool = False) -> list[str]:
    """Eval documents come from the validation file; calibration documents from a different (train) file: disjoint shards."""
    from datasets import load_dataset

    cfg = load("models.yaml")["datasets"]["c4"]
    f = "en/c4-train.00001-of-01024.json.gz" if train else load("tasks.yaml")["perplexity"]["c4"]["file"]
    ds = load_dataset(cfg["repo"], data_files={"x": f}, split="x", revision=cfg["revision"], streaming=True)
    out = []
    for r in ds:
        out.append(r["text"])
        if len(out) >= n_docs:
            break
    return out


def text_windows(tok, text: str, window: int) -> np.ndarray:
    from scripts.eval.ppl import make_windows

    return make_windows(np.array(tok.encode(text, add_special_tokens=False), dtype=np.int64), window)


def calibration_batches(tok, docs: list[str], n_seq: int = 128, seq_len: int = 512, batch: int = 8) -> list[dict]:
    import torch

    ids = np.array(tok.encode("\n\n".join(docs), add_special_tokens=False), dtype=np.int64)
    n = min(n_seq, len(ids) // seq_len)
    if n < n_seq:
        raise ValueError(f"only {n} calibration sequences of {seq_len} tokens available, need {n_seq}")
    seqs = torch.from_numpy(ids[: n * seq_len].reshape(n, seq_len))
    return [{"input_ids": seqs[i:i + batch], "attention_mask": torch.ones_like(seqs[i:i + batch])} for i in range(0, n, batch)]


def eval_texts_for_scan(tok) -> dict[str, list[str]]:
    """Texts of the evaluation sets that exist as plain text here (MNLI, WikiText-2, C4 eval). The lm_eval suites are added by
    `lm_eval_texts` on the machine that has their datasets."""
    out = {"mnli-m": [], "mnli-mm": [], "wt2": [], "c4": []}
    for key, split in (("mnli-m", "validation_matched"), ("mnli-mm", "validation_mismatched")):
        out[key] = [r["premise"] + " " + r["hypothesis"] for r in load_mnli(split)]
    out["wt2"] = [p for p in wikitext_test_text().split("\n\n") if p.strip()]
    out["c4"] = c4_docs(load("tasks.yaml")["perplexity"]["c4"]["documents"])
    return out


def lm_eval_texts(limit: int | None = None) -> dict[str, list[str]]:
    """Request texts of the lm_eval suites (HellaSwag, ARC-Easy, PIQA, WinoGrande, LAMBADA, MMLU), for the scan."""
    from lm_eval.tasks import TaskManager, get_task_dict

    cfg = load("tasks.yaml")["tasks"]
    out: dict[str, list[str]] = {}
    tm = TaskManager()
    for name, t in cfg.items():
        d = get_task_dict([t["lm_eval"]], tm)
        texts: list[str] = []
        stack = list(d.values())
        while stack:
            task = stack.pop()
            if isinstance(task, dict):
                stack.extend(task.values())
                continue
            docs = task.eval_docs
            for i, doc in enumerate(docs):
                if limit and i >= limit:
                    break
                # all string fields of the raw document (context, endings, question, sentence): the rendered prompt can be an index
                # (WinoGrande renders "1"), which would scan nothing
                parts = []
                for v in doc.values():
                    if isinstance(v, str):
                        parts.append(v)
                    elif isinstance(v, (list, tuple)):
                        parts.extend(x for x in v if isinstance(x, str))
                texts.append(" ".join(parts))
        out[name] = texts
    return out


def build_stage2(tok, n_tokens: int, out_dir: Path, scan_sets: dict[str, list[str]], max_docs: int = 50_000_000) -> dict:
    """Stream FineWeb-Edu (sample-10BT), drop documents with any 13-gram hit against the evaluation sets, tokenise, and write the shared
    uint32 token list with a manifest (shard/stream position, counts, sha256). Residual hits are reported."""
    from datasets import load_dataset

    cfg = load("models.yaml")["datasets"]["fineweb_edu"]
    out_dir.mkdir(parents=True, exist_ok=True)
    index = EvalIndex(scan_sets, n=13)
    ds = load_dataset(cfg["repo"], "sample-10BT", split="train", revision=cfg["revision"], streaming=True)
    eos = tok.eos_token_id
    total, docs_seen, docs_dropped = 0, 0, 0
    hit_items: dict[str, set[int]] = {n: set() for n in scan_sets}
    h = hashlib.sha256()
    path = out_dir / "stage2_tokens.bin"
    with open(path, "wb") as f:
        buf: list[str] = []

        def flush(batch: list[str]):
            nonlocal total, docs_dropped
            keep, hits = scan_documents(batch, index)
            for n, s in hits.items():
                hit_items[n] |= s
            for text, k in zip(batch, keep):
                if not k:
                    docs_dropped += 1
                    continue
                ids = tok.encode(text, add_special_tokens=False) + [eos]
                a = np.asarray(ids, dtype=np.uint32).tobytes()
                f.write(a); h.update(a)
                total += len(ids)

        for r in ds:
            docs_seen += 1
            buf.append(r["text"])
            if len(buf) == 512:
                flush(buf); buf = []
            if total >= n_tokens or docs_seen >= max_docs:
                break
        if buf and total < n_tokens:
            flush(buf)
    man = {"file": path.name, "tokens": total, "sha256": h.hexdigest(), "documents_seen": docs_seen, "documents_dropped": docs_dropped,
           "dataset": cfg["repo"], "revision": cfg["revision"], "config": "sample-10BT",
           "decontamination": rates_with_unscanned(hit_items, scan_sets, index), "scan": "13-gram + containment, documents with any hit dropped"}
    (out_dir / "stage2_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man
