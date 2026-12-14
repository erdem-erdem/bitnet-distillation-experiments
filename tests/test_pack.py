import copy

import pytest
import torch

from scripts.model.convert import bit_linears, convert_qwen3
from scripts.model.load import tiny_qwen3
from scripts.pack.packed_model import PackedBitLinear, packed_modules, to_k2
from scripts.pack.size import count_bytes, parent_bytes, save_packed, ternary_layer_ratio, whole_model_ratio
from scripts.pack.trits import pack_2bit, pack_5trit, unpack_2bit, unpack_5trit


@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 7, 10, 64, 1001])
def test_round_trips_exact(n):
    g = torch.Generator().manual_seed(n)
    t = torch.randint(-1, 2, (n,), generator=g).to(torch.int8)
    assert torch.equal(unpack_2bit(pack_2bit(t), n), t)
    assert torch.equal(unpack_5trit(pack_5trit(t), n), t)
    assert pack_2bit(t).numel() == -(-n // 4) and pack_5trit(t).numel() == -(-n // 5)


def test_5trit_extremes_fit_a_byte():
    t = torch.full((5,), 1, dtype=torch.int8)
    assert int(pack_5trit(t)[0]) == 242
    assert torch.equal(unpack_5trit(pack_5trit(t), 5), t)


def test_rejects_non_ternary():
    with pytest.raises(ValueError):
        pack_2bit(torch.tensor([2]))


def _pair(subln=True):
    k1 = tiny_qwen3(layers=2)
    convert_qwen3(k1, True, subln)
    k2 = copy.deepcopy(k1)
    to_k2(k2)
    return k1, k2


def _ids():
    g = torch.Generator().manual_seed(5)
    return torch.randint(0, 300, (3, 9), generator=g)


def test_weight_identity_k1_vs_k2_bit_for_bit():
    from scripts.quant.ternary import weight_quant

    k1, k2 = _pair()
    d1 = dict(bit_linears(k1))
    for name, pm in packed_modules(k2):
        assert torch.equal(pm.dense_weight(), weight_quant(d1[name].weight))


def test_k1_k2_logits_identical_fp32():
    k1, k2 = _pair()
    with torch.no_grad():
        assert torch.equal(k1(_ids()).logits, k2(_ids()).logits)


def test_k1_k2_logits_identical_bf16_autocast():
    k1, k2 = _pair()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(k1(_ids()).logits, k2(_ids()).logits)


def test_k2_keeps_only_packed_weights():
    _, k2 = _pair()
    assert not bit_linears(k2)
    assert all(m.packed.dtype == torch.uint8 for _, m in packed_modules(k2))
    names = [n for n, _ in k2.named_parameters()]
    assert not any(n.endswith(("q_proj.weight", "gate_proj.weight")) for n in names)


def test_byte_counts_and_ratio_ceiling():
    parent = tiny_qwen3(layers=2)
    pb = parent_bytes(parent)
    conv = tiny_qwen3(layers=2)
    convert_qwen3(conv, True, True)
    c2 = count_bytes(conv, "2bit")
    c5 = count_bytes(conv, "5trit")
    assert c5["total_bytes"] < c2["total_bytes"] < pb["total_bytes"]
    assert sum(pb["by_component"].values()) == pb["total_bytes"]
    # tied embedding counted once
    assert pb["by_component"]["embeddings"] == 300 * 64 * 2
    assert whole_model_ratio(pb, c2) < pb["total_bytes"] / (pb["by_component"]["embeddings"] + pb["by_component"]["norms"])
    assert ternary_layer_ratio(pb, c2) > 7                     # about 16/2 minus scale overhead
    assert c2["ternary_weights"] == sum(m.weight.numel() for _, m in bit_linears(conv))


def test_file_size_close_to_count(tmp_path):
    conv = tiny_qwen3(layers=2)
    convert_qwen3(conv, True, True)
    counted = count_bytes(conv, "2bit")["total_bytes"]
    to_k2(conv)
    size = save_packed(conv, tmp_path / "m.safetensors")
    n_tensors = len(conv.state_dict()) + sum(1 for _ in packed_modules(conv))
    assert counted <= size <= counted + 160 * n_tensors + 256   # container overhead only: per-tensor header entry and shape tensor


def test_packed_file_round_trips_to_export_state(tmp_path):
    from scripts.model.convert import export_state
    from scripts.pack.io import load_packed_export

    m = tiny_qwen3(layers=2)
    convert_qwen3(m, True, True)
    ex = export_state(m)
    to_k2(m)
    save_packed(m, tmp_path / "m.safetensors")
    back = load_packed_export(tmp_path / "m.safetensors")
    for k, v in ex.items():
        if k == "lm_head.weight":
            continue                                            # tied: stored once under the embedding
        assert k in back, k
        if "subln" in k or ".weight" in k and v.dim() == 2 and "proj" in k:
            assert torch.equal(back[k].float(), v.float()), k
