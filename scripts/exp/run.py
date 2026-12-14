"""Experiment entry point. One subcommand per job; every job is resumable and writes a `.done` marker.

    python -m scripts.exp.build_inputs --model q3-0p6b --stage2-tokens 300000000      (inputs, Stage-2 token list, scan)
    python -m scripts.exp.run train-psft    --model q3-0p6b
    python -m scripts.exp.run train-b1      --model q3-0p6b
    torchrun --nproc_per_node=2 -m scripts.exp.run train-s2 --model q3-0p6b --arm b2 --tokens 300000000   (or one card)
    python -m scripts.exp.run train-s3      --model q3-0p6b --arm b2          (teacher: the P-SFT checkpoint)
    python -m scripts.exp.run ptq           --model q3-0p6b --arm ptq1-p
    python -m scripts.exp.run eval          --model q3-0p6b --arm b2 --stage final --suite mnli|general|all
Measurements (size, parity, efficiency, noise): scripts/exp/measure.py. Throughput pilot: scripts/exp/pilot.py.

Recipe values with a `proposal` source run only with --allow-proposals (pilot); the freeze (G3) removes every proposal (SPEC D-07).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.common import ids
from scripts.common.config import UnsourcedValue, load
from scripts.common.paths import DATA, RESULTS
from scripts.exp import arms
from scripts.exp.results import write_result
from scripts.train.loop import init_dist


def recipe(stage: str, allow_proposals: bool) -> dict:
    r = load("recipe.yaml")[stage]
    out = {}
    for k, e in r.items():
        src = str(e["source"])
        if src.upper().startswith("UNSOURCED"):
            raise UnsourcedValue(f"{stage}.{k}: no source (O-6)")
        if src.startswith("proposal") and not allow_proposals:
            raise UnsourcedValue(f"{stage}.{k}: still a proposal; confirm it (O-6) or pass --allow-proposals for a pilot")
        out[k] = e["value"]
    return out


def device_name(dev: torch.device) -> str:
    if dev.type == "cuda":
        n = torch.cuda.get_device_name(dev).lower()
        return "h100" if "h100" in n else n.replace(" ", "").replace("nvidia", "").replace("geforce", "")
    return "cpu"


def _stage3_cfg(args, mode: str) -> dict:
    c = recipe("stage3_common", args.allow_proposals)
    c["micro_batch"] = args.micro_batch or 32            # global batch 32: one micro-batch (activations of ~100 tokens x 32 are small)
    c["log_every"] = args.log_every
    c["ckpt_every"] = args.ckpt_every if args.ckpt_every is not None else 3000   # a full-state save is 7 GB at 0.6B
    return c


def mnli_train_examples(tok, cache: Path):
    from scripts.exp.inputs import mnli_examples

    if cache.exists():
        d = torch.load(cache, weights_only=False)
        return d["ex"]
    ex, trunc, _ = mnli_examples(tok, "train")
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ex": ex, "truncated": trunc}, cache)
    return ex


def cmd_train_s3(args, arm: str) -> None:
    from scripts.exp.inputs import encode_fn, tokenizer
    from scripts.train.data import label_token_ids
    from scripts.train.stage3 import run_stage3

    dist = init_dist()
    tok = tokenizer(args.model)
    lab = label_token_ids(encode_fn(tok))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ex = mnli_train_examples(tok, DATA / f"mnli_train_{args.model}.pt")
    cfg = _stage3_cfg(args, arm)
    student = arms.build(args.model, arm)
    teacher = None
    if arm in ("b2", "e"):
        s2 = arms.require_done(arms.train_dir(args.model, arm, "s2", args.tag)) / "ckpt.pt"      # a finished Stage 2 only
        student.load_state_dict(torch.load(s2, map_location="cpu", weights_only=False)["model"])
        teacher = arms.load_arm(args.model, "psft", "final", torch.float32)    # evaluated and distilled as the same model (fp32 weights, bf16 autocast)
    rd = arms.train_dir(args.model, arm, "final", args.tag)
    run_stage3(student, teacher, ex, lab, pad, cfg, rd, dist, precision="bf16", max_steps=args.max_steps)


def cmd_train_s2(args) -> None:
    from scripts.train.data import TokenFile
    from scripts.train.stage2 import run_stage2

    dist = init_dist()
    r = recipe("stage2", args.allow_proposals)
    tokens = TokenFile(Path(args.token_file or DATA / "stage2" / "stage2_tokens.bin"), r["seq_len"])
    per_step = r["global_batch"] * (r["seq_len"] - 1)
    steps = int(args.tokens // per_step)
    if steps * r["global_batch"] > tokens.n:
        raise ValueError(f"the token list has {tokens.n} sequences, the budget needs {steps * r['global_batch']}: one pass at most, "
                         "the same list for B2 and E (rebuild it larger)")
    man = Path(args.token_file or DATA / "stage2" / "stage2_tokens.bin").with_name("stage2_manifest.json")
    if man.exists() and json.loads(man.read_text(encoding="utf-8"))["tokens"] != len(tokens.arr):
        raise ValueError("token file size differs from its manifest")
    micro = args.micro_batch or {"q3-0p6b": 16, "q3-1p7b": 8}[args.model]      # memory estimate in reviews/all_quality_1.md QL-01
    cfg = dict(seed=r["seed"], global_batch=r["global_batch"], micro_batch=micro, steps=steps, lr=r["lr"],
               weight_decay=r["weight_decay"], warmup_steps=int(round(r["warmup_ratio"] * steps)), min_ratio=r["min_ratio"],
               schedule=r["schedule"], grad_clip=r["grad_clip"], ckpt_every=args.ckpt_every if args.ckpt_every is not None else 1500,
               log_every=args.log_every,
               betas=tuple(r["betas"]), eps=r["eps"])
    model = arms.build(args.model, args.arm)
    run_stage2(model, tokens, cfg, arms.train_dir(args.model, args.arm, "s2", args.tag), dist, precision="bf16", max_steps=args.max_steps)


def cmd_ptq(args) -> None:
    from scripts.exp import inputs as I
    from scripts.ptq.ptq import ptq0, ptq1
    from scripts.train.data import collate, label_token_ids

    dev = init_dist().device
    arm = args.arm
    parent = "psft" if arm.endswith("psft") else "p"
    model = arms.load_arm(args.model, parent, "final" if parent == "psft" else "base")
    tok = I.tokenizer(args.model)
    report = {}
    if arm.startswith("ptq0"):
        ptq0(model)
    else:
        if parent == "p":
            batches = I.calibration_batches(tok, I.c4_docs(300, train=True), 128, 512, 8)
        else:
            lab = label_token_ids(I.encode_fn(tok))
            ex = mnli_train_examples(tok, DATA / f"mnli_train_{args.model}.pt")
            pick = np.random.default_rng(12345).choice(len(ex), 128, replace=False)
            batches = [collate([ex[i] for i in pick[j:j + 8]], lab, tok.pad_token_id or 0) for j in range(0, 128, 8)]
            batches = [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"].long()} for b in batches]
        report = ptq1(model, batches, dev)
    d = arms.train_dir(args.model, arm, "ptq")
    arms.save_state(model, d / "ckpt.pt")
    (d / "ptq_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (d / ".done").write_text("ok")


def cmd_eval(args) -> None:
    from scripts.eval.mnli import evaluate_mnli
    from scripts.eval.ppl import window_nll
    from scripts.exp import inputs as I
    from scripts.train.data import label_token_ids

    dist = init_dist()
    dev = dist.device
    dn = device_name(dev)
    model = arms.load_arm(args.model, args.arm, args.stage, tag=args.tag)
    path = "k0" if arms.ARCH[args.arm][0] is False else "k1"
    tok = I.tokenizer(args.model)
    extras = {"tok": str(args.s2_tokens_m)} if args.s2_tokens_m is not None else {}
    if args.suite in ("mnli", "all"):
        lab = label_token_ids(I.encode_fn(tok))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        for ev, split in (("mnli-m", "validation_matched"), ("mnli-mm", "validation_mismatched")):
            ex, trunc, _ = I.mnli_examples(tok, split)
            res = evaluate_mnli(model, ex, lab, pad, dev, batch_size=args.batch_size, order_seed=args.order_seed)
            key = ids.run_key(args.model, args.arm, args.stage, path, ev, **(extras if args.arm == "b2" else {}))
            write_result(key, res["accuracy"], dn, items={"correct": res["correct"], "correct_unrestricted": res["correct_unrestricted"], "loss": res["loss"]},
                         meta={"n": len(ex), "truncated": trunc, "accuracy_unrestricted": res["accuracy_unrestricted"], "label_share": res["label_share"]})
    if args.suite in ("general", "all"):
        win = load("tasks.yaml")["perplexity"]["window"]
        for ev, text in (("wt2", I.wikitext_test_text()), ("c4", "\n\n".join(I.c4_docs(load("tasks.yaml")["perplexity"]["c4"]["documents"])))):
            w = I.text_windows(tok, text, win)
            nll = window_nll(model, w, dev, batch_size=args.batch_size)
            key = ids.run_key(args.model, args.arm, args.stage, path, ev, **(extras if args.arm == "b2" else {}))
            write_result(key, float(np.exp(nll.mean())), dn, items={"nll": nll}, meta={"windows": len(w), "window": win})
        if not args.skip_zeroshot:
            from scripts.eval.zeroshot import run_zeroshot

            zs = run_zeroshot(model, tok, dev, batch_size=min(args.batch_size, 16), limit=args.limit)   # the harness keeps full-vocabulary log-probs
            for name, r in zs.items():
                key = ids.run_key(args.model, args.arm, args.stage, path, name, **(extras if args.arm == "b2" else {}))
                if "NA" in r:
                    write_result(key, None, dn, na_reason=r["NA"])
                else:
                    write_result(key, r["accuracy"], dn, items={"correct": r["correct"]}, meta={"n": r["n"], "metric": r["metric"], "chance": r["chance"]})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train-psft", "train-b1", "train-s2", "train-s3", "ptq", "eval"])
    ap.add_argument("--model", default="q3-0p6b", choices=ids.MODELS)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--stage", default="final")
    ap.add_argument("--suite", default="all", choices=["mnli", "general", "all"])
    ap.add_argument("--tokens", type=float, default=3e8)
    ap.add_argument("--token-file", default=None)
    ap.add_argument("--micro-batch", type=int, default=None, help="Stage 2: 16 (0.6B) or 8 (1.7B); Stage 3: 32")
    ap.add_argument("--tag", default="", help="separate run folder for a variant budget (Q7), e.g. tok300m")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=None, help="default 1500 (Stage 2) / 3000 (Stage 3); a full-state save is 7 GB at 0.6B")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--order-seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--s2-tokens-m", type=int, default=None)
    ap.add_argument("--skip-zeroshot", action="store_true")
    ap.add_argument("--allow-proposals", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "train-psft":
        cmd_train_s3(args, "psft")
    elif args.cmd == "train-b1":
        cmd_train_s3(args, "b1")
    elif args.cmd == "train-s3":
        cmd_train_s3(args, args.arm)
    elif args.cmd == "train-s2":
        cmd_train_s2(args)
    elif args.cmd == "ptq":
        cmd_ptq(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
