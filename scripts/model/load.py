"""Load a pinned Qwen3 checkpoint (configs/models.yaml) and build tiny random models for tests."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM


def load_qwen3(repo: str, revision: str, dtype: torch.dtype = torch.float32, device: str | None = None):
    m = AutoModelForCausalLM.from_pretrained(repo, revision=revision, torch_dtype=dtype)
    return m.to(device) if device else m


def tiny_qwen3(seed: int = 0, vocab: int = 300, layers: int = 3, tie: bool = True, dtype=torch.float32) -> Qwen3ForCausalLM:
    """Random tiny model with the real structure (GQA 4 query vs 2 KV heads, head_dim 16, tied head)."""
    torch.manual_seed(seed)
    cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, vocab_size=vocab, tie_word_embeddings=tie,
                      max_position_embeddings=256, rms_norm_eps=1e-6)
    return Qwen3ForCausalLM(cfg).to(dtype).eval()
