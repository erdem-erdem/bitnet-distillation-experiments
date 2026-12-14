"""Stage 3 (paper section 3.3): task fine-tuning on MNLI, label-token framing.

Modes (the model passed in decides what is quantised or has SubLN):
- `ce`:      L = L_CE                                  P-SFT (16-bit) and B1 (the paper's BitNet-SFT, ternary, no SubLN)
- `distill`: L = L_CE + lambda*L_LD + gamma*L_AD       B2 (ternary, SubLN, Stage 2) and E (control, no quantisation), teacher P-SFT

Runs on one card (SPEC D-14: two arms at once, one per card, so no data parallelism is needed here); the global batch is the paper's 32.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from scripts.train.data import Example, StepSampler, collate
from scripts.train.loop import (DistInfo, JsonlLog, Schedule, Throughput, assert_finite, autocast_ctx, config_fingerprint,
                                load_checkpoint, make_optimizer, mark_done, save_checkpoint)
from scripts.train.losses import attention_relation_loss, logits_kd_loss, total_loss


class QKVCapture:
    """Forward hooks on q_proj, k_proj, v_proj of one layer (outputs of the projections, as the paper's Q, K, V states).
    The hooks leave every other layer free to use fused attention."""

    def __init__(self, model: nn.Module, layer: int):
        cfg = model.config
        attn = model.model.layers[layer].self_attn
        self.heads = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.num_key_value_heads)
        self.head_dim = cfg.head_dim
        self.out: list[torch.Tensor | None] = [None, None, None]
        self.handles = [getattr(attn, n).register_forward_hook(self._make(i)) for i, n in enumerate(("q_proj", "k_proj", "v_proj"))]

    def _make(self, i):
        def hook(_mod, _inp, out):
            self.out[i] = out
        return hook

    def states(self) -> list[torch.Tensor]:
        res = []
        for x, h in zip(self.out, self.heads):
            B, L, _ = x.shape
            res.append(x.view(B, L, h, self.head_dim).transpose(1, 2))
        return res

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def answer_logits(model: nn.Module, batch: dict, device: torch.device) -> torch.Tensor:
    """Logits at the last real prompt token only: [B, V]. The LM head is applied to B vectors, not B*L."""
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    h = model.model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
    idx = batch["last_idx"].to(device)
    hl = h[torch.arange(h.shape[0], device=device), idx]
    return model.lm_head(hl)


def stage3_losses(student, teacher, batch, cfg, cap_s, cap_t, device, ac) -> dict[str, torch.Tensor]:
    target = batch["target_token"].to(device)
    with ac:
        logits_s = answer_logits(student, batch, device)
    ce = F.cross_entropy(logits_s.float(), target)
    out = {"ce": ce}
    if teacher is None:
        out["total"] = ce
        return out
    with torch.no_grad(), ac:
        logits_t = answer_logits(teacher, batch, device)
    ld = logits_kd_loss(logits_s, logits_t, cfg["tau"])
    ad = attention_relation_loss(cap_s.states(), cap_t.states(), cfg["split_heads"], cfg["relation_temperature"],
                                 mask=batch["attention_mask"].to(device), alpha=cfg.get("alpha", 1.0))
    out.update(ld=ld, ad=ad, total=total_loss(ce, ld, ad, cfg["lam"], cfg["gamma"]))
    return out


def run_stage3(student: nn.Module, teacher: nn.Module | None, examples: list[Example], label_ids, pad_id: int, cfg: dict,
               run_dir: Path, dist: DistInfo, precision: str = "bf16", resume: bool = True, max_steps: int | None = None) -> dict:
    """cfg keys: seed, global_batch, micro_batch, epochs, lr, weight_decay, warmup_ratio, schedule, grad_clip, log_every,
    ckpt_every, and for distillation tau, lam, gamma, split_heads, relation_temperature, relation_layer."""
    run_dir.mkdir(parents=True, exist_ok=True)
    device = dist.device
    student.to(device).train()
    cap_s = cap_t = None
    if teacher is not None:
        teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        cap_s, cap_t = QKVCapture(student, cfg["relation_layer"]), QKVCapture(teacher, cfg["relation_layer"])
    opt = make_optimizer(student, cfg["lr"], cfg["weight_decay"], tuple(cfg.get("betas", (0.9, 0.999))), cfg.get("eps", 1e-8))
    sampler = StepSampler(len(examples), cfg["global_batch"], cfg["seed"])
    total = sampler.total_steps(cfg["epochs"])
    sched = Schedule(cfg["lr"], total, int(round(cfg["warmup_ratio"] * total)), cfg.get("min_ratio", 0.0), cfg.get("schedule", "linear"))
    ck = run_dir / "ckpt.pt"
    fp = config_fingerprint(cfg, len(examples))
    start = load_checkpoint(ck, student, opt, fingerprint=fp) if resume and ck.exists() else 0
    log = JsonlLog(run_dir / "train.jsonl", dist.is_main)
    last = total if max_steps is None else min(total, start + max_steps)
    mb = cfg["micro_batch"]
    ac = autocast_ctx(device, precision)
    thr = Throughput()
    acc: dict[str, torch.Tensor] = {}
    cnt = 0
    for step in range(start, last):
        idx = sampler.indices(step)
        micro = [idx[j:j + mb] for j in range(0, len(idx), mb)]
        ntok = 0
        real = [sum(len(examples[i].ids) for i in m) for m in micro]
        for m, real_m in zip(micro, real):
            batch = collate([examples[i] for i in m], label_ids, pad_id)
            ntok += int(batch["attention_mask"].sum())
            losses = stage3_losses(student, teacher, batch, cfg, cap_s, cap_t, device, ac)
            # CE and KD are means over examples, the relation loss a mean over real tokens: each is weighted across micro-batches by its
            # own count, so the accumulated gradient equals the one of the whole global batch (any micro_batch gives the same step)
            w_ex, w_tok = len(m) / len(idx), real_m / sum(real)
            if teacher is None:
                bwd = losses["ce"] * w_ex
            else:
                bwd = (losses["ce"] + cfg["lam"] * losses["ld"]) * w_ex + cfg["gamma"] * losses["ad"] * w_tok
            bwd.backward()
            for k, v in losses.items():
                if k != "total":
                    acc[k] = acc.get(k, 0) + v.detach() * (w_tok if k == "ad" else w_ex)
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), cfg["grad_clip"])
        for g in opt.param_groups:
            g["lr"] = sched.lr(step)
        opt.step()
        opt.zero_grad(set_to_none=True)
        cnt += 1
        thr.tick(ntok)
        if (step + 1) % cfg["log_every"] == 0 or step + 1 == last:
            parts = {k: float(v / cnt) for k, v in acc.items()}
            parts["total"] = parts["ce"] + (cfg["lam"] * parts["ld"] + cfg["gamma"] * parts["ad"] if teacher is not None else 0.0)
            assert_finite(parts["total"], float(gn), step + 1)
            log.write(step=step + 1, lr=sched.lr(step), grad_norm=float(gn), tokens_per_s=thr.report(device), **parts)
            acc, cnt = {}, 0
        if cfg.get("ckpt_every") and (step + 1) % cfg["ckpt_every"] == 0:
            save_checkpoint(ck, student, opt, step + 1, fingerprint=fp)
    if cap_s:
        cap_s.remove(); cap_t.remove()
    if last == total:
        save_checkpoint(ck, student, opt, total, fingerprint=fp)
        mark_done(run_dir, {"stage": "s3", "steps": total, "epochs": cfg["epochs"]})
    return {"steps_done": last, "total_steps": total}
