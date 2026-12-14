"""Turn a pulled-back packed K2 checkpoint into an HF-style folder for the llama.cpp fork's converter (K3 route, D-12).

    python -m scripts.gguf.prepare_hf --packed results/export/q3-0p6b__b2__final.safetensors --model q3-0p6b --out build/hf_b2

The folder holds `model.safetensors` (every ternary linear as `scale * {-1,0,+1}`, the form the I2_S writer needs: it keeps only the sign and the
maximum of a tensor, docs/BITNET_REPO_AUDIT.md section 3), the SubLN weights under the names the patched converter expects
(`self_attn.o_proj.subln.weight`, `mlp.down_proj.subln.weight`), the pinned config and the tokenizer files. The gguf-py name table, the converter
subclass and the `qwen3` graph patch (FFN down-norm without a gate-input norm) are separate work that needs the Windows toolchain (open question
O-5, tasks P4.13 to P4.15); this script is only the input side and is tested without the toolchain.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import save_file

from scripts.common.config import load
from scripts.pack.io import load_packed_export


def prepare(packed: Path, model_key: str, out: Path) -> dict:
    from huggingface_hub import hf_hub_download

    state = load_packed_export(packed)
    m = load("models.yaml")[model_key]
    out.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.contiguous() for k, v in state.items()}
    if "lm_head.weight" not in tensors and m["tie_word_embeddings"]:
        pass                                                   # tied: the converter reads the embedding for the head
    save_file(tensors, str(out / "model.safetensors"))
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
        try:
            shutil.copy(hf_hub_download(m["repo"], name, revision=m["revision"]), out / name)
        except Exception:                                      # a file the repo does not have is simply absent
            continue
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    cfg["bitdistill"] = {"subln": True, "ternary_linears": "scale * {-1,0,+1} per tensor", "source_packed": packed.name}
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return {"tensors": len(tensors), "folder": str(out)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packed", required=True)
    ap.add_argument("--model", default="q3-0p6b")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    print(prepare(Path(a.packed), a.model, Path(a.out)))


if __name__ == "__main__":
    main()
