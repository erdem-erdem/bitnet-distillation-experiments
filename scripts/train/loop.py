"""Shared training machinery: precision, optimiser, schedule, distributed init, checkpoints with resume, JSONL logs.

Precision policy (SPEC section 5): fp32 master (latent) weights and optimiser state, bf16 compute through autocast.
Resume: a checkpoint holds the model, the optimiser and the step; the data order is a function of the step (data.StepSampler), so
a resumed run reproduces the uninterrupted one.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from scripts.common.paths import done_marker


@dataclass
class Schedule:
    peak_lr: float
    total_steps: int
    warmup_steps: int
    min_ratio: float = 0.0
    kind: str = "linear"                      # 'linear' or 'cosine' decay after warm-up

    def lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.peak_lr * (step + 1) / max(1, self.warmup_steps)
        frac = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        frac = min(max(frac, 0.0), 1.0)
        shape = 1 - frac if self.kind == "linear" else 0.5 * (1 + math.cos(math.pi * frac))
        return self.peak_lr * (self.min_ratio + (1 - self.min_ratio) * shape)


def make_optimizer(model: nn.Module, lr: float, weight_decay: float, betas=(0.9, 0.999), eps: float = 1e-8, fused: bool | None = None):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "norm" in n or "embed" in n else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if fused is None:
        fused = torch.cuda.is_available()
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=fused)


def autocast_ctx(device: torch.device, precision: str):
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


@dataclass
class DistInfo:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    device: torch.device = torch.device("cpu")

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_dist(force_backend: str | None = None) -> DistInfo:
    """Initialise torch.distributed when launched by torchrun (WORLD_SIZE > 1); otherwise a single process."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world > 1:
        import torch.distributed as dist

        backend = force_backend or ("nccl" if device.type == "cuda" else "gloo")
        dist.init_process_group(backend=backend)
    return DistInfo(rank, world, local, device)


class JsonlLog:
    def __init__(self, path: Path, enabled: bool = True):
        self.path, self.enabled = path, enabled
        if enabled:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **kw) -> None:
        if self.enabled:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(kw) + "\n")


def config_fingerprint(cfg: dict, n_items: int) -> str:
    """Hash of everything that must be the same for a resume to continue the same run (lr, steps, batch, seed, data size)."""
    keys = sorted(k for k in cfg if k not in ("ckpt_every", "log_every", "micro_batch"))
    blob = json.dumps({k: cfg[k] for k in keys}, sort_keys=True, default=str) + f"|{n_items}"
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def assert_finite(loss: float, grad_norm: float, step: int) -> None:
    """A NaN or Inf loss or gradient norm stops the run before it can be saved (one NaN gradient makes every parameter NaN)."""
    if not (math.isfinite(loss) and math.isfinite(grad_norm)):
        raise FloatingPointError(f"non-finite loss {loss} or grad norm {grad_norm} at step {step}; the last checkpoint is the last good state")


def save_checkpoint(path: Path, model: nn.Module, opt: torch.optim.Optimizer, step: int, extra: dict | None = None,
                    fingerprint: str | None = None) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "extra": extra or {}, "fingerprint": fingerprint}, tmp)
    os.replace(tmp, path)                      # atomic: a killed job never leaves a half-written checkpoint


def load_checkpoint(path: Path, model: nn.Module, opt: torch.optim.Optimizer | None = None, fingerprint: str | None = None) -> int:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if fingerprint is not None and ck.get("fingerprint") not in (None, fingerprint):
        raise RuntimeError("checkpoint was written by a run with a different configuration (lr, steps, batch, seed or data); "
                           "refusing to resume it; use a new run directory")
    model.load_state_dict(ck["model"])
    if opt is not None:
        opt.load_state_dict(ck["opt"])
    return int(ck["step"])


def mark_done(run_dir: Path, info: dict) -> None:
    done_marker(run_dir).write_text(json.dumps(info), encoding="utf-8")


class Throughput:
    """Tokens per second without a host sync per step: call `tick(tokens)` each step and `report()` when logging."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.tokens = 0

    def tick(self, tokens: int) -> None:
        self.tokens += tokens

    def report(self, device: torch.device) -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - self.t0
        tps = self.tokens / dt if dt > 0 else 0.0
        self.t0, self.tokens = time.perf_counter(), 0
        return tps
