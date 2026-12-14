"""Build the pinned inputs (P1) on a machine with network access: evaluation windows, calibration set record, Stage-2 token list with the
decontamination scan, and `data/manifest.json` (counts and sha256 of every file).

    python -m scripts.exp.build_inputs --model q3-0p6b --stage2-tokens 500000000 [--scan-lm-eval]

The Stage-2 list is built once at the largest size the sizing rule may need (SPEC section 8: up to 0.5B per arm) and shared by B2 and E;
a smaller budget uses its prefix. Stage 2 never sees an evaluation item: documents with any 13-gram hit are dropped (SPEC 7.7).
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from scripts.common.config import load
from scripts.common.paths import DATA
from scripts.exp import inputs as I


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="q3-0p6b")
    ap.add_argument("--stage2-tokens", type=int, default=500_000_000)
    ap.add_argument("--scan-lm-eval", action="store_true", help="include HellaSwag, ARC-Easy, PIQA, WinoGrande, LAMBADA, MMLU texts in the scan")
    ap.add_argument("--skip-stage2", action="store_true")
    args = ap.parse_args(argv)
    tok = I.tokenizer(args.model)
    out = DATA
    out.mkdir(parents=True, exist_ok=True)
    cfg = load("tasks.yaml")["perplexity"]
    man: dict = {"model": args.model, "tokenizer_vocab": len(tok)}

    wt = I.text_windows(tok, I.wikitext_test_text(), cfg["window"])
    c4 = I.text_windows(tok, "\n\n".join(I.c4_docs(cfg["c4"]["documents"])), cfg["window"])
    (out / "windows").mkdir(exist_ok=True)
    np.save(out / "windows" / "wt2.npy", wt)
    np.save(out / "windows" / "c4.npy", c4)
    man["windows"] = {"wt2": list(wt.shape), "c4": list(c4.shape), "window": cfg["window"]}

    mnli = {}
    for split in ("validation_matched", "validation_mismatched"):
        ex, trunc, _ = I.mnli_examples(tok, split)
        mnli[split] = {"n": len(ex), "truncated": trunc, "mean_len": float(np.mean([len(e.ids) for e in ex])), "max_len": max(len(e.ids) for e in ex)}
    man["mnli"] = mnli

    if not args.skip_stage2:
        scan = I.eval_texts_for_scan(tok)
        if args.scan_lm_eval:
            scan.update(I.lm_eval_texts())
        man["stage2"] = I.build_stage2(tok, args.stage2_tokens, out / "stage2", scan)
    for f in sorted(out.rglob("*.npy")) + sorted(out.rglob("stage2_tokens.bin")):
        man.setdefault("files", {})[str(f.relative_to(out))] = sha256_file(f)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "files"}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
