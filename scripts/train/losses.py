"""Stage-3 loss terms of BitDistill (paper section 3.3, Eq. 8 to 14, Algorithm 1 on p.5).

    L = L_CE + lambda * L_LD + gamma * L_AD            (Eq. 13)

- L_CE: cross-entropy of the label token (Eq. 14, one answer token per example, label-token framing).
- L_LD: KL(P_teacher || P_student) of the temperature-softened distributions (Eq. 8, 9), tau = 5. Reduction: batch mean over the
  answer positions. The paper gives no tau^2 factor and none is used.
- L_AD: MiniLM-style attention-relation distillation at one layer, implemented as Algorithm 1: for each of Q, K, V states
  [B, heads, L, d] regroup into `split_heads` relation heads of size D = heads*d/split_heads, L2-normalise, take the L x L
  relation matrix, divide by `temperature`, row-softmax (clamped at 1e-8), KL(teacher || student) with `batchmean` over the
  B*split_heads*L rows, summed over Q, K and V.

Not stated by the paper and fixed by us (docs/PAPER_TRACE.md rows 12, 22): the layer, `split_heads`, `temperature` (Algorithm 1 uses a
variable it never defines; with a unit-norm relation matrix and temperature 1 the loss is small, which is consistent with gamma = 1e5),
and padding. The only addition to Algorithm 1 is an optional padding mask: masked columns get probability zero and masked rows are
excluded from the mean. With `mask=None` the function equals Algorithm 1 exactly (tested against a literal transcription).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def logits_kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, tau: float) -> torch.Tensor:
    """KL(P_T || P_S) with temperature tau, mean over rows; logits are [N, V] in fp32."""
    s = F.log_softmax(student_logits.float() / tau, dim=-1)
    t = F.softmax(teacher_logits.float() / tau, dim=-1)
    return F.kl_div(s, t, reduction="batchmean", log_target=False)


def _relation(x: torch.Tensor, split_heads: int, temperature: float) -> torch.Tensor:
    """[B, heads, L, d] -> relation logits [B, split_heads, L, L] exactly as Algorithm 1 (regroup, normalise, matmul, / T)."""
    B, heads, L, d = x.shape
    D = heads * d // split_heads
    x = F.normalize(x.transpose(1, 2).reshape(B, L, split_heads, D).transpose(1, 2), dim=-1)
    return torch.matmul(x, x.transpose(-2, -1)) / temperature


def attention_relation_loss(student_qkv, teacher_qkv, split_heads: int, temperature: float = 1.0,
                            mask: torch.Tensor | None = None, alpha: float = 1.0) -> torch.Tensor:
    """student_qkv, teacher_qkv: sequences of three tensors [B, heads_i, L, d] (Q, K, V); heads may differ between Q and K/V.
    mask: optional bool [B, L], True for real tokens. alpha: the paper's alpha_i (Eq. 11, 1.0 for the single layer)."""
    total = 0.0
    for s_state, t_state in zip(student_qkv, teacher_qkv):
        B, _, L, _ = s_state.shape
        s_rel = _relation(s_state.float(), split_heads, temperature)
        t_rel = _relation(t_state.float(), split_heads, temperature)
        if mask is None:
            s_prob = F.softmax(s_rel.reshape(-1, L), dim=-1).clamp(min=1e-8)
            t_prob = F.softmax(t_rel.reshape(-1, L), dim=-1).clamp(min=1e-8)
            total = total + F.kl_div(torch.log(s_prob), t_prob, reduction="batchmean", log_target=False)
        else:
            col = mask[:, None, None, :]                                         # keys that exist
            neg = torch.finfo(s_rel.dtype).min
            s_prob = F.softmax(s_rel.masked_fill(~col, neg), dim=-1).clamp(min=1e-8)
            t_prob = F.softmax(t_rel.masked_fill(~col, neg), dim=-1).clamp(min=1e-8)
            kl = t_prob * (torch.log(t_prob) - torch.log(s_prob))                # elementwise KL terms
            kl = kl.masked_fill(~col, 0.0).sum(-1)                               # [B, split, L] per row
            row = mask[:, None, :].expand_as(kl)
            total = total + (kl * row).sum() / row.sum().clamp(min=1)
    return alpha * total


def total_loss(ce: torch.Tensor, ld: torch.Tensor | None, ad: torch.Tensor | None, lam: float, gamma: float) -> torch.Tensor:
    out = ce
    if ld is not None:
        out = out + lam * ld
    if ad is not None:
        out = out + gamma * ad
    return out
