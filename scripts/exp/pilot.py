"""Throughput pilot (P6.6): replaces the budget estimates of SPEC section 8 with measurements. There is no tuning step (D-07).

    python -m scripts.exp.pilot --model q3-0p6b --what stage2 --steps 30                    (one card)
    torchrun --nproc_per_node=2 -m scripts.exp.pilot --model q3-0p6b --what stage2 --steps 30    (two cards: scaling)
    python -m scripts.exp.pilot --model q3-0p6b --what stage3 --steps 30                    (one arm per card: run it on each card)
    python -m scripts.exp.pilot --model q3-0p6b --what eval | efficiency

Stage 2 uses a synthetic token file (throughput does not depend on the token values); Stage 3 uses synthetic prompts of the measured
mean MNLI length (about 70 tokens is an assumption until `--mnli-len` is set from the real tokenizer).
Output: results/pilot/<model>__<what>__w<world>.json with tokens/s, steps/s, peak memory, and (for 2 cards) all-reduce time.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from scripts.common.paths import DATA, RESULTS
from scripts.exp import arms
from scripts.train.data import Example, TokenFile, write_token_file
from scripts.train.loop import init_dist


def build(model: str, arm: str, dtype=torch.float32):
    """`tiny` is a random 3-layer Qwen3 for the local software smoke (P3.5, P3.6); anything else is a pinned checkpoint."""
    if model != "tiny":
        return arms.build(model, arm, dtype)
    from scripts.model.convert import convert_qwen3
    from scripts.model.load import tiny_qwen3

    m = tiny_qwen3(vocab=151936, dtype=dtype)
    t_, s_ = arms.ARCH[arm]
    if t_ or s_:
        convert_qwen3(m, t_, s_)
    return m


def synth_tokens(n_seq: int, seq: int, dist, vocab: int = 150000) -> TokenFile:
    """Rank 0 writes the file, every rank waits, then maps it (two ranks writing the same file would truncate each other's mapping)."""
    p = DATA / "pilot" / f"synth_{n_seq}x{seq}.bin"
    p.parent.mkdir(parents=True, exist_ok=True)
    if dist.is_main and not p.exists():
        rng = np.random.default_rng(0)
        write_token_file(p, [rng.integers(0, vocab, size=n_seq * seq, dtype=np.uint32)])
    if dist.world > 1:
        import torch.distributed as td
        td.barrier()
    return TokenFile(p, seq)


def pilot_stage2(args, dist) -> dict:
    from scripts.train.stage2 import run_stage2

    seq, gb = 512, args.global_batch
    toks = synth_tokens(max(gb * (args.steps + 2), 512), seq, dist)
    cfg = dict(seed=0, global_batch=gb, micro_batch=args.micro_batch, steps=args.steps, lr=2e-5, weight_decay=0.1, warmup_steps=2,
               min_ratio=0.1, schedule="cosine", grad_clip=1.0, ckpt_every=0, log_every=5)
    model = build(args.model, args.arm)
    rd = RESULTS / "pilot" / f"{args.model}__stage2__w{dist.world}_run"
    if rd.exists():
        import shutil
        shutil.rmtree(rd)
    if dist.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dist.device)
    t0 = time.perf_counter()
    run_stage2(model, toks, cfg, rd, dist, precision="bf16", resume=False)
    if dist.device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    log = [json.loads(l) for l in open(rd / "train.jsonl")] if dist.is_main else []
    tps = [r["tokens_per_s"] for r in log[1:]] or [r["tokens_per_s"] for r in log]     # skip the first window (warm-up)
    return {"tokens_per_s_median": float(np.median(tps)) if tps else None, "seconds": dt,
            "peak_mem_gb": torch.cuda.max_memory_allocated(dist.device) / 1e9 if dist.device.type == "cuda" else None,
            "global_batch": gb, "seq": seq, "arm": args.arm}


def pilot_stage3(args, dist) -> dict:
    from scripts.train.stage3 import run_stage3

    rng = np.random.default_rng(0)
    n = 32 * (args.steps + 2)
    ex = [Example(rng.integers(0, 150000, size=args.mnli_len).tolist(), int(rng.integers(0, 3))) for _ in range(n)]
    lab = [9834, 7196, 902]                                    # the single-token label words of the Qwen3 vocabulary
    r = {"seed": 0, "global_batch": 32, "micro_batch": args.micro_batch, "epochs": 1, "lr": 2e-5, "weight_decay": 0.01,
         "warmup_ratio": 0.06, "schedule": "linear", "grad_clip": 1.0, "log_every": 5, "ckpt_every": 0, "tau": 5.0, "lam": 10.0,
         "gamma": 1e5, "split_heads": 2 if args.model == "tiny" else 8, "relation_temperature": 1.0, "relation_layer": 2 if args.model == "tiny" else 27}
    student = build(args.model, args.arm)
    teacher = build(args.model, "psft", torch.bfloat16) if args.arm in ("b2", "e") else None
    rd = RESULTS / "pilot" / f"{args.model}__stage3_{args.arm}_run"
    if rd.exists():
        import shutil
        shutil.rmtree(rd)
    if dist.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dist.device)
    t0 = time.perf_counter()
    run_stage3(student, teacher, ex, lab, 0, r, rd, dist, precision="bf16", resume=False, max_steps=args.steps)
    if dist.device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    log = [json.loads(l) for l in open(rd / "train.jsonl")]
    tps = [x["tokens_per_s"] for x in log[1:]] or [x["tokens_per_s"] for x in log]
    return {"steps_per_s": args.steps / dt, "tokens_per_s_median": float(np.median(tps)), "seconds": dt, "mnli_len_assumed": args.mnli_len,
            "peak_mem_gb": torch.cuda.max_memory_allocated(dist.device) / 1e9 if dist.device.type == "cuda" else None, "arm": args.arm}


def allreduce_ms(dist, mb: int = 1200) -> float | None:
    """Time of one all-reduce of `mb` MB (about the bf16 gradient size of 0.6B parameters)."""
    if dist.world == 1:
        return None
    import torch.distributed as td

    x = torch.zeros(mb * 250_000, device=dist.device)
    for _ in range(3):
        td.all_reduce(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        td.all_reduce(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 5 * 1e3


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="q3-0p6b")
    ap.add_argument("--what", choices=["stage2", "stage3"], default="stage2")
    ap.add_argument("--arm", default="b2")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--global-batch", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--mnli-len", type=int, default=70)
    args = ap.parse_args(argv)
    dist = init_dist()
    res = pilot_stage2(args, dist) if args.what == "stage2" else pilot_stage3(args, dist)
    res["allreduce_ms_1200MB"] = allreduce_ms(dist)
    res["world"] = dist.world
    if dist.is_main:
        out = RESULTS / "pilot"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.model}__{args.what}_{args.arm}__w{dist.world}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
