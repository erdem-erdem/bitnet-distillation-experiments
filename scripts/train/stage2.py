"""Stage 2 (paper section 3.2, Eq. 7): continued pre-training of the (ternary, SubLN) model with next-token cross-entropy
on a small corpus. The same loop runs the control E (quantisation off) because the model decides what is quantised.

Memory: the LM-head logits are never materialised for the whole batch; the loss is computed in checkpointed chunks, so the cost is
one chunk of logits at a time (the vocabulary is 151,936).
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from scripts.train.data import StepSampler, TokenFile, rank_slice
from scripts.train.loop import (DistInfo, JsonlLog, Schedule, Throughput, assert_finite, autocast_ctx, config_fingerprint,
                                load_checkpoint, make_optimizer, mark_done, save_checkpoint)


def _chunk_loss(h: torch.Tensor, w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h, w.to(h.dtype) if h.dtype != w.dtype else w).float()
    return F.cross_entropy(logits, t, reduction="sum")


def chunked_lm_loss(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Mean cross-entropy over all positions; hidden [N, H], targets [N]. Equal to the full-logits loss."""
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, hidden.shape[0], chunk):
        total = total + checkpoint(_chunk_loss, hidden[i:i + chunk], weight, targets[i:i + chunk], use_reentrant=False)
    return total / hidden.shape[0]


class Stage2Module(nn.Module):
    """Wrapper whose forward returns the loss, so DistributedDataParallel sees the whole computation."""

    def __init__(self, model: nn.Module, chunk: int = 4096):
        super().__init__()
        self.model, self.chunk = model, chunk

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
        return chunked_lm_loss(h.reshape(-1, h.shape[-1]), self.model.lm_head.weight, ids[:, 1:].reshape(-1), self.chunk)


def run_stage2(model: nn.Module, tokens: TokenFile, cfg: dict, run_dir: Path, dist: DistInfo, precision: str = "bf16",
               resume: bool = True, max_steps: int | None = None) -> dict:
    """cfg keys: seed, global_batch (sequences), micro_batch (per rank), steps, lr, weight_decay, warmup_steps, min_ratio,
    schedule, grad_clip, ckpt_every, log_every, betas, eps."""
    run_dir.mkdir(parents=True, exist_ok=True)
    device = dist.device
    mod = Stage2Module(model).to(device)
    ddp = nn.parallel.DistributedDataParallel(mod, device_ids=[dist.local_rank] if device.type == "cuda" else None) if dist.world > 1 else mod
    opt = make_optimizer(model, cfg["lr"], cfg["weight_decay"], tuple(cfg.get("betas", (0.9, 0.999))), cfg.get("eps", 1e-8))
    total = int(cfg["steps"])
    sched = Schedule(cfg["lr"], total, int(cfg["warmup_steps"]), cfg.get("min_ratio", 0.0), cfg.get("schedule", "linear"))
    sampler = StepSampler(tokens.n, cfg["global_batch"], cfg["seed"])
    ck = run_dir / "ckpt.pt"
    start = load_checkpoint(ck, model, opt, fingerprint=config_fingerprint(cfg, tokens.n)) if resume and ck.exists() else 0
    log = JsonlLog(run_dir / "train.jsonl", dist.is_main)
    last = total if max_steps is None else min(total, start + max_steps)
    mb = cfg["micro_batch"]
    if (cfg["global_batch"] // dist.world) % mb or cfg["global_batch"] % dist.world:
        raise ValueError("per-rank batch must be a whole number of micro-batches (equal weights in the accumulation)")
    fp = config_fingerprint(cfg, tokens.n)
    thr = Throughput()
    ac = autocast_ctx(device, precision)
    running = torch.zeros((), device=device)
    cnt = 0
    model.train()
    for step in range(start, last):
        idx = rank_slice(sampler.indices(step), dist.rank, dist.world)
        micro = [idx[j:j + mb] for j in range(0, len(idx), mb)]
        for k, m in enumerate(micro):
            ids = tokens.get(m).to(device, non_blocking=True)
            sync = contextlib.nullcontext() if (dist.world == 1 or k == len(micro) - 1) else ddp.no_sync()
            with sync, ac:
                loss = ddp(ids) / len(micro)
            loss.backward()
            running += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])    # checked for finiteness at the next log step
        for g in opt.param_groups:
            g["lr"] = sched.lr(step)
        opt.step()
        opt.zero_grad(set_to_none=True)
        cnt += 1
        thr.tick(len(idx) * dist.world * (tokens.seq_len - 1))
        if (step + 1) % cfg["log_every"] == 0 or step + 1 == last:
            if dist.world > 1:                      # every rank joins the collective; the logged loss is the global mean
                torch.distributed.all_reduce(running)
                running /= dist.world
            val = (running / cnt).item()
            assert_finite(val, float(gn), step + 1)
            cnt = 0
            log.write(step=step + 1, loss=val, lr=sched.lr(step), grad_norm=float(gn), tokens_per_s=thr.report(device))
            running.zero_()
        if dist.is_main and cfg.get("ckpt_every") and (step + 1) % cfg["ckpt_every"] == 0:
            save_checkpoint(ck, model, opt, step + 1, fingerprint=fp)
    if last == total:
        if dist.is_main:
            save_checkpoint(ck, model, opt, total, fingerprint=fp)
            mark_done(run_dir, {"stage": "s2", "steps": total, "tokens": total * cfg["global_batch"] * (tokens.seq_len - 1)})
    return {"steps_done": last, "total_steps": total}
