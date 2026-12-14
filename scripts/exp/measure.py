"""Measurements that are not training or accuracy evaluation: size (E1), sparsity, parity, efficiency (E2), noise floor.

    python -m scripts.exp.measure size       --model q3-0p6b [--arm b2 --stage final]
    python -m scripts.exp.measure parity     --model q3-0p6b --arm b2 --stage final     (stand-in: --arm ptq0-p --stage ptq)
    python -m scripts.exp.measure efficiency --model q3-0p6b --arm b2 --stage final [--card 0]
    python -m scripts.exp.measure noise      --model q3-0p6b --arm ptq0-p --stage ptq
Every row prints its kernel path; efficiency rows are K0 (parent) and K2 (packed, unpack per layer): K2 time is an upper bound.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from scripts.bench import parity as PAR
from scripts.bench import timing as TM
from scripts.bench.gpu import EnergyMeter, gpu_state
from scripts.common import ids
from scripts.common.config import load
from scripts.common.paths import DATA, RESULTS
from scripts.exp import arms
from scripts.exp.results import write_result
from scripts.exp.run import device_name
from scripts.model.convert import bit_linears, convert_qwen3
from scripts.pack.packed_model import to_k2
from scripts.pack.size import count_bytes, parent_bytes, save_packed, ternary_layer_ratio, whole_model_ratio
from scripts.quant.ternary import weight_quant_parts


def _bf16_params(model: torch.nn.Module) -> torch.nn.Module:
    """16-bit resident remainder: parameters to bf16, buffers (packed bytes, fp32 scales, rope tables) untouched."""
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    return model


def cmd_size(args) -> None:
    dn = "calc"          # exact arithmetic from shapes: device independent, belongs in the headline table
    parent = arms.build(args.model, "p")
    pb = parent_bytes(parent)
    write_result(ids.run_key(args.model, "p", "base", "k0", "size"), float(pb["total_bytes"]), dn, meta=pb)
    conv = arms.build(args.model, "b2")
    c2, c5 = count_bytes(conv, "2bit"), count_bytes(conv, "5trit")
    meta = {"parent": pb, "2bit": c2, "5trit": c5, "ratio_whole_2bit": whole_model_ratio(pb, c2), "ratio_whole_5trit": whole_model_ratio(pb, c5),
            "ratio_ternary_layers_2bit": ternary_layer_ratio(pb, c2), "ratio_ternary_layers_5trit": ternary_layer_ratio(pb, c5)}
    k2 = to_k2(conv)
    out = DATA / "size_check" / f"{args.model}.safetensors"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta["disk_bytes_2bit_file"] = save_packed(k2, out)
    write_result(ids.run_key(args.model, "b2", "final", "k2", "size"), float(c2["total_bytes"]), dn, meta=meta)
    print(json.dumps({k: v for k, v in meta.items() if k.startswith("ratio") or k.startswith("disk")}, indent=1))


def sparsity(model: torch.nn.Module) -> dict:
    out = {}
    for n, m in bit_linears(model):
        q, _ = weight_quant_parts(m.weight.detach(), m.mult)
        out[n] = {"minus": float((q == -1).float().mean()), "zero": float((q == 0).float().mean()), "plus": float((q == 1).float().mean())}
    return out


def parity_prompts(tok, n: int, length: int) -> np.ndarray:
    from scripts.exp import inputs as I

    cfg = load("tasks.yaml")["perplexity"]
    w = I.text_windows(tok, I.wikitext_test_text(), cfg["window"])
    return w[:n, :length]


def cmd_parity(args) -> None:
    from scripts.exp import inputs as I

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dn = device_name(dev)
    bc = load("bench.yaml")["parity"]
    tok = I.tokenizer(args.model)
    prompts = parity_prompts(tok, bc["windows"], bc["window_length"])
    k1 = arms.load_arm(args.model, args.arm, args.stage, torch.float32).to(dev)
    k2 = to_k2(copy.deepcopy(k1))          # packed on the evaluation device: the scale `mean(|W|)` is a device-dependent reduction
    ident = PAR.weight_identity(k1, k2)
    spread = PAR.batch_spread(k1, prompts, dev)
    res = PAR.logit_parity(k1, k2, prompts, dev)
    ok = ident["pass"] and PAR.passes_k1_k2(res, spread)
    key = ids.run_key(args.model, args.arm, args.stage, "k2", "parity", pair="k1k2")
    write_result(key, float(ok), dn, meta={"weight_identity": ident, "logits": res, "k1_vs_k1_spread": spread})
    print(json.dumps({"pass": ok, "weight_identity": ident["pass"], **res, "spread_kl": spread["mean_kl"]}, indent=1))


def _other_cards(card: int) -> str:
    """State of every other card (SPEC 7.6: the second card must be idle; its processes and power are recorded)."""
    import subprocess

    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,power.draw,memory.used,utilization.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout
        return "\n".join([f"card {card} is the timed card", smi.strip(), "compute processes:", apps.strip() or "none"])
    except Exception as e:  # noqa: BLE001
        return f"NA: {type(e).__name__}"


def cmd_efficiency(args) -> None:
    dev = torch.device("cuda", args.card) if torch.cuda.is_available() else torch.device("cpu")
    dn = device_name(dev) + ("-smoke" if args.small else "")      # --small rows are never headline rows (build_master: only `h100`)
    bc = load("bench.yaml")
    grid = {"batch": [1, 8], "context": [512, 2048]} if args.small else bc["grid"]
    state = gpu_state(args.card)
    k0 = _bf16_params(arms.build(args.model, "p", torch.bfloat16)).to(dev)
    lat = arms.load_arm(args.model, args.arm, args.stage, torch.float32).to(dev)
    k2 = _bf16_params(to_k2(lat))
    meters = EnergyMeter(args.card) if dev.type == "cuda" else None
    idle = meters.measure_idle(bc["idle_baseline_seconds"]) if meters and meters.available else None
    arm_key = {"A": ("p", "base", "k0", k0), "B": (args.arm, args.stage, "k2", k2)}
    other = _other_cards(args.card)
    res = {"A": TM.resident_weight_bytes(k0), "B": TM.resident_weight_bytes(k2)}
    meta0 = {"gpu": state, "idle_power_w": idle, "other_cards_state": other, "protocol": {k: bc[k] for k in ("eager", "cache", "precision", "gen_tokens", "order")},
             "resident_weight_bytes": {"k0": TM.resident_weight_bytes(k0), "k2": TM.resident_weight_bytes(k2)}}
    g = torch.Generator().manual_seed(0)
    for bs in grid["batch"]:
        for ctx in grid["context"]:
            prompt = torch.randint(0, 150000, (bs, ctx), generator=g).to(dev)
            cells = {"A": [], "B": []}
            try:
                for which in ["A"] * bc["warmup_runs"] + ["B"] * bc["warmup_runs"]:      # warm-up at the real shape: allocator growth and kernel choice
                    TM.run_cell(arm_key[which][3], prompt, 2, dev, other_resident_bytes=res["B" if which == "A" else "A"])
                for rep_i, which in enumerate(TM.abba_order(bc["repeats"])):
                    em = meters if (meters and meters.available) else None
                    cell = TM.run_cell(arm_key[which][3], prompt, bc["gen_tokens"], dev, energy=em, other_resident_bytes=res["B" if which == "A" else "A"])
                    cells[which].append(cell)
            except torch.cuda.OutOfMemoryError as e:
                for which in "AB":
                    a, st, path, _ = arm_key[which]
                    for ev in ("ttft", "prefill", "decode", "mem", "energy"):
                        write_result(ids.run_key(args.model, a, st, path, ev, bs=bs, ctx=ctx, rep=0, dev=dn), None, dn,
                                     na_reason=f"out of memory at batch {bs}, context {ctx}")
                torch.cuda.empty_cache()
                continue
            for which, cl in cells.items():
                a, st, path, _ = arm_key[which]
                for rep_i, c in enumerate(cl):
                    for ev, val in (("ttft", c.ttft_ms), ("prefill", c.prefill_tok_s), ("decode", c.decode_tok_s), ("mem", float(c.peak_mem_bytes))):
                        write_result(ids.run_key(args.model, a, st, path, ev, bs=bs, ctx=ctx, rep=rep_i, dev=dn), val, dn, meta=meta0 if rep_i == 0 else None)
                    if c.energy_j is not None:
                        write_result(ids.run_key(args.model, a, st, path, "energy", bs=bs, ctx=ctx, rep=rep_i, dev=dn), c.energy_j / c.tokens, dn)
            print(f"bs={bs} ctx={ctx}", {w: TM.summarize(cl)["decode_tok_s"]["median"] for w, cl in cells.items()})


def cmd_noise(args) -> None:
    from scripts.eval.mnli import evaluate_mnli
    from scripts.exp import inputs as I
    from scripts.train.data import label_token_ids

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dn = device_name(dev)
    tok = I.tokenizer(args.model)
    lab = label_token_ids(I.encode_fn(tok))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ex, _, _ = I.mnli_examples(tok, "validation_matched")
    path = "k0" if not arms.ARCH[args.arm][0] else "k1"
    model = arms.load_arm(args.model, args.arm, args.stage)
    base = evaluate_mnli(model, ex, lab, pad, dev, batch_size=64)
    for rep in (1, 2):
        again = evaluate_mnli(model, ex, lab, pad, dev, batch_size=48 + 7 * rep, order_seed=rep)
        flips = float((again["pred"] != base["pred"]).mean())
        write_result(ids.run_key(args.model, args.arm, args.stage, path, "noise", rep=rep), flips, dn,
                     meta={"unit": "fraction of items whose prediction changed", "acc_base": base["accuracy"], "acc_again": again["accuracy"],
                           "max_abs_loss_diff": float(np.abs(again["loss"] - base["loss"]).max()), "checkpoint": f"{args.arm}/{args.stage}"})
        print(rep, flips, base["accuracy"], again["accuracy"])


def cmd_lossmag(args) -> None:
    """Magnitudes of the Stage-3 loss terms at step 0 on real MNLI training prompts (EX-02): CE, lambda*KD, gamma*AD for the relation
    temperature 1.0 and 5.0. The teacher is P (a stand-in for P-SFT, which does not exist before training); the student is the B2 or E
    architecture built from P. No gradient, no metric; this informs the O-7 decision at the freeze, it does not select on a result."""
    import contextlib

    from scripts.exp import inputs as I
    from scripts.exp.run import recipe
    from scripts.train.data import collate, label_token_ids
    from scripts.train.stage3 import QKVCapture, stage3_losses

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = recipe("stage3_common", True)
    tok = I.tokenizer(args.model)
    lab = label_token_ids(I.encode_fn(tok))
    rows = I.load_mnli("train")
    rng = np.random.default_rng(1)
    pick = rng.choice(len(rows), args.n, replace=False)
    from scripts.train.data import encode_mnli
    ex, _ = encode_mnli(I.encode_fn(tok), [rows[i] for i in pick], r["max_len"])
    teacher = arms.build(args.model, "p", torch.bfloat16).to(dev).eval()
    student = arms.build(args.model, args.arm, torch.float32).to(dev).eval()
    cap_t, cap_s = QKVCapture(teacher, r["relation_layer"]), QKVCapture(student, r["relation_layer"])
    ac = torch.autocast(dev.type, dtype=torch.bfloat16)
    out = {}
    with torch.no_grad():
        for temp in (1.0, 5.0):
            cfg = dict(r, relation_temperature=temp)
            acc = {}
            for i in range(0, len(ex), args.micro):
                b = collate(ex[i:i + args.micro], lab, tok.pad_token_id or 0)
                lo = stage3_losses(student, teacher, b, cfg, cap_s, cap_t, dev, ac)
                for k, v in lo.items():
                    acc[k] = acc.get(k, 0.0) + float(v) * len(b["label"])
            n = len(ex)
            m = {k: v / n for k, v in acc.items()}
            out[f"relation_temperature={temp}"] = {"ce": m["ce"], "kd": m["ld"], "lam*kd": r["lam"] * m["ld"], "ad": m["ad"],
                                                   "gamma*ad": r["gamma"] * m["ad"], "total": m["total"]}
    meta = {"arm": args.arm, "teacher": "P (stand-in for P-SFT)", "n_examples": len(ex), "layer": r["relation_layer"], "split_heads": r["split_heads"]}
    d = RESULTS / "pilot"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"lossmag__{args.model}__{args.arm}.json").write_text(json.dumps({"meta": meta, "terms": out}, indent=1), encoding="utf-8")
    print(json.dumps({"meta": meta, "terms": out}, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["size", "parity", "efficiency", "noise", "lossmag"])
    ap.add_argument("--model", default="q3-0p6b", choices=ids.MODELS)
    ap.add_argument("--arm", default="b2")
    ap.add_argument("--stage", default="final")
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--n", type=int, default=64, help="lossmag: number of MNLI training examples")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--small", action="store_true", help="local smoke grid; rows still go to the local table")
    args = ap.parse_args(argv)
    {"size": cmd_size, "parity": cmd_parity, "efficiency": cmd_efficiency, "noise": cmd_noise, "lossmag": cmd_lossmag}[args.cmd](args)


if __name__ == "__main__":
    main()
