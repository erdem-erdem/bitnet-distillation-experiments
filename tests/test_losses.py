"""Each loss term against a literal transcription of the paper's formulas (value and gradient)."""
import torch
import torch.nn.functional as F

from scripts.train.losses import attention_relation_loss, logits_kd_loss, total_loss


def naive_kd(s, t, tau):
    # Eq. 8 and 9 written with explicit loops over examples
    n, v = s.shape
    out = 0.0
    for i in range(n):
        ps = torch.exp(s[i] / tau) / torch.exp(s[i] / tau).sum()
        pt = torch.exp(t[i] / tau) / torch.exp(t[i] / tau).sum()
        out = out + (pt * (pt.log() - ps.log())).sum()
    return out / n


def algorithm1(student_states, teacher_states, split_heads, temperature):
    # literal transcription of Algorithm 1 (paper p.5); states are lists of [B, heads, L, d]
    loss = 0.0
    for i in range(3):
        s_values, t_values = student_states[i], teacher_states[i]
        B, heads, L, d = s_values.shape
        D = heads * d // split_heads
        s_values = F.normalize(s_values.transpose(1, 2).reshape(B, L, split_heads, D).transpose(1, 2), dim=-1)
        t_values = F.normalize(t_values.transpose(1, 2).reshape(B, L, split_heads, D).transpose(1, 2), dim=-1)
        s_relation = torch.matmul(s_values, s_values.transpose(-2, -1))
        t_relation = torch.matmul(t_values, t_values.transpose(-2, -1))
        s_relation = (s_relation / temperature).reshape(-1, L)
        t_relation = (t_relation / temperature).reshape(-1, L)
        s_prob = F.softmax(s_relation, dim=-1).clamp(min=1e-8)
        t_prob = F.softmax(t_relation, dim=-1).clamp(min=1e-8)
        loss = loss + F.kl_div(torch.log(s_prob), t_prob, reduction="batchmean", log_target=False)
    return loss


def _states(seed, heads=(4, 2, 2), B=2, L=7, d=16, grad=False):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(B, h, L, d, generator=g).requires_grad_(grad) for h in heads]


def test_kd_value_and_grad_match_naive():
    g = torch.Generator().manual_seed(0)
    s = torch.randn(5, 11, generator=g, requires_grad=True)
    t = torch.randn(5, 11, generator=g)
    a = logits_kd_loss(s, t, 5.0)
    s2 = s.detach().clone().requires_grad_(True)
    b = naive_kd(s2, t, 5.0)
    assert torch.allclose(a, b, atol=1e-6)
    a.backward(); b.backward()
    assert torch.allclose(s.grad, s2.grad, atol=1e-7)
    assert logits_kd_loss(t, t, 5.0).abs() < 1e-7                   # zero when student equals teacher


def test_relation_loss_equals_algorithm1_value_and_grad():
    s = _states(1, grad=True)
    t = _states(2)
    mine = attention_relation_loss(s, t, split_heads=2, temperature=1.0)
    s2 = [x.detach().clone().requires_grad_(True) for x in s]
    ref = algorithm1(s2, t, 2, 1.0)
    assert torch.allclose(mine, ref, atol=1e-6, rtol=1e-5)
    mine.backward(); ref.backward()
    for a, b in zip(s, s2):
        assert torch.allclose(a.grad, b.grad, atol=1e-6, rtol=1e-4)


def test_relation_loss_zero_for_identical_and_temperature_used():
    t = _states(3)
    assert attention_relation_loss(t, [x.clone() for x in t], 2).abs() < 1e-6
    s = _states(4)
    assert not torch.allclose(attention_relation_loss(s, t, 2, 1.0), attention_relation_loss(s, t, 2, 0.1))


def test_mask_all_true_equals_unmasked_and_pad_is_ignored():
    s, t = _states(5), _states(6)
    full = torch.ones(2, 7, dtype=torch.bool)
    assert torch.allclose(attention_relation_loss(s, t, 2, mask=full), attention_relation_loss(s, t, 2), atol=1e-6, rtol=1e-5)
    # changing the content of masked positions does not change the loss
    m = full.clone(); m[:, 5:] = False
    s_alt = [x.clone() for x in s]
    for x in s_alt:
        x[:, :, 5:, :] += 10.0
    a = attention_relation_loss(s, t, 2, mask=m)
    b = attention_relation_loss(s_alt, t, 2, mask=m)
    assert torch.allclose(a, b, atol=1e-6)


def test_total_loss_composition():
    ce, ld, ad = torch.tensor(1.0), torch.tensor(0.5), torch.tensor(1e-6)
    assert torch.isclose(total_loss(ce, ld, ad, 10.0, 1e5), torch.tensor(1.0 + 5.0 + 0.1))
    assert total_loss(ce, None, None, 10.0, 1e5) == ce
