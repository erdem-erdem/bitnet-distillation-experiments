import pytest
import torch

from scripts.model.convert import (bit_linears, convert_qwen3, count_by_name, export_state, set_subln_enabled,
                                   unique_param_count)
from scripts.model.load import tiny_qwen3
from scripts.quant.ternary import BitLinear, weight_quant


def _ids(v=300):
    g = torch.Generator().manual_seed(3)
    return torch.randint(0, v, (2, 11), generator=g)


def test_identity_setting_is_exact():
    m = tiny_qwen3()
    ref = m(_ids()).logits
    place = convert_qwen3(m, ternary=False, subln=False)
    assert not place.ternary_paths and not place.subln_paths
    assert torch.equal(m(_ids()).logits, ref)


def test_subln_only_adds_two_norms_per_block_and_identity_matches():
    m = tiny_qwen3()
    n0 = unique_param_count(m)
    ref = m(_ids()).logits
    place = convert_qwen3(m, ternary=False, subln=True)
    assert len(place.subln_paths) == 2 * 3
    cfg = m.config
    for path, width in place.subln_widths.items():
        want = cfg.num_attention_heads * cfg.head_dim if "o_proj" in path else cfg.intermediate_size
        assert width == want
        assert m.get_parameter(path + ".weight").eq(1).all()
    assert unique_param_count(m) == n0 + 3 * (cfg.num_attention_heads * cfg.head_dim + cfg.intermediate_size)
    set_subln_enabled(m, False)
    assert torch.equal(m(_ids()).logits, ref)                      # E at step 0 equals P when SubLN is identity
    set_subln_enabled(m, True)
    assert not torch.allclose(m(_ids()).logits, ref)                # and it is not a no-op otherwise


def test_ternary_placement_and_untouched_parts():
    m = tiny_qwen3()
    emb = m.model.embed_tokens.weight
    place = convert_qwen3(m, ternary=True, subln=False)
    assert len(place.ternary_paths) == 7 * 3
    assert len(bit_linears(m)) == 7 * 3
    assert m.model.embed_tokens.weight is emb and m.lm_head.weight is emb   # tied, not converted
    assert not isinstance(m.lm_head, BitLinear)
    assert m(_ids()).logits.shape == (2, 11, 300)


def test_double_conversion_rejected():
    m = tiny_qwen3()
    convert_qwen3(m, True, True)
    with pytest.raises(RuntimeError):
        convert_qwen3(m, True, True)


def test_param_counts_tied_once():
    m = tiny_qwen3()
    by_name = count_by_name(m)
    assert sum(by_name.values()) == unique_param_count(m)
    assert "lm_head.weight" not in by_name                          # tied: counted once under the embedding


def test_export_is_already_ternary_times_scale():
    m = tiny_qwen3()
    convert_qwen3(m, True, True)
    ex = export_state(m)
    w = m.model.layers[0].mlp.gate_proj.weight
    assert torch.equal(ex["model.layers.0.mlp.gate_proj.weight"], weight_quant(w))
    s = 1 / w.abs().mean()
    vals = (ex["model.layers.0.mlp.gate_proj.weight"] * s).round()
    assert set(vals.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert "model.layers.0.mlp.down_proj.subln.weight" in ex
    assert "model.layers.0.self_attn.o_proj.subln.weight" in ex
    assert "model.layers.0.mlp.down_proj.weight" in ex
    assert not any(".proj." in k for k in ex)


def test_subln_sits_at_the_input_of_the_projection_and_rest_stays_16bit():
    m = tiny_qwen3()
    convert_qwen3(m, True, True)
    seen = {}
    layer = m.model.layers[0]
    for name, mod in (("o", layer.self_attn.o_proj.proj), ("down", layer.mlp.down_proj.proj)):
        mod.register_forward_pre_hook(lambda _m, args, name=name: seen.__setitem__(name, args[0].detach()))
    m(_ids())
    for name in ("o", "down"):
        ms = (seen[name] ** 2).mean(-1)
        assert torch.allclose(ms, torch.ones_like(ms), atol=0.1), name       # RMS-normalised input of the projection: the norm is before it
    assert not any(isinstance(mod, BitLinear) for n, mod in m.named_modules() if "norm" in n or n.endswith("lm_head"))
    assert all(p.dtype == torch.float32 for p in m.parameters())
