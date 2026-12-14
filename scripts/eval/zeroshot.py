"""Zero-shot suite through lm_eval with the converted model passed as an in-memory object (no saved-and-reloaded copy).

The wrapper asserts the harness version, the item counts (when `expected_n` is set in configs/tasks.yaml) and returns per-item correctness
vectors for the paired bootstrap. A task that cannot run is returned as NA with the reason, never skipped silently.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts.common.config import load


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())


def run_zeroshot(model: nn.Module, tokenizer, device: torch.device, tasks: list[str] | None = None, batch_size: int = 16,
                 limit: int | None = None, precision: str = "bf16") -> dict[str, dict]:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    cfg = load("tasks.yaml")
    if _version_tuple(lm_eval.__version__) < _version_tuple(cfg["harness_min"]):
        raise RuntimeError(f"lm_eval {lm_eval.__version__} older than {cfg['harness_min']}")
    names = tasks or list(cfg["tasks"])
    model.to(device).eval()
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, device=str(device),
              dtype="bfloat16" if precision == "bf16" else "float32")
    out: dict[str, dict] = {}
    for name in names:
        t = cfg["tasks"][name]
        try:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(precision == "bf16")):
                res = lm_eval.simple_evaluate(model=lm, tasks=[t["lm_eval"]], num_fewshot=cfg["num_fewshot"], limit=limit,
                                              log_samples=True, bootstrap_iters=0)
        except torch.cuda.OutOfMemoryError as e:           # the only failure recorded as NA; anything else (network, a bug) stops the run
            torch.cuda.empty_cache()
            out[name] = {"NA": f"out of memory: {str(e)[:160]}"}
            continue
        samples = res["samples"]
        # mmlu is a group: its subtasks each have samples; concatenate in task-name order for a stable item order
        keys = sorted(samples)
        metric = t["metric"]
        vec = np.array([s[metric] for k in keys for s in samples[k] if metric in s], dtype=np.float64)
        n = len(vec)
        if t.get("expected_n") is not None and limit is None and n != t["expected_n"]:
            raise AssertionError(f"{name}: {n} items, expected {t['expected_n']}")
        out[name] = {"correct": vec, "accuracy": float(vec.mean()) if n else float("nan"), "n": n, "metric": metric,
                     "chance": t["chance"], "lm_eval_version": lm_eval.__version__}
    return out
