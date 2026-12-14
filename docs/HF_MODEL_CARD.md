---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen3-0.6B-Base
tags:
- ternary
- bitnet
- 1.58-bit
- bitdistill
- quantization
- qat
- distillation
- qwen3
- mnli
datasets:
- HuggingFaceFW/fineweb-edu
- nyu-mll/glue
metrics:
- accuracy
- perplexity
---

# Qwen3-0.6B-BitDistill-W1.58A8 (MNLI, Packed 2-Bit Ternary)

A **1.58-bit ternary (`W1.58A8`)** conversion of [`Qwen/Qwen3-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-0.6B-Base) trained with the 3-stage **BitNet Distillation (BitDistill)** recipe ([arXiv 2510.13998v1](https://arxiv.org/abs/2510.13998v1)) for MNLI natural language inference.

- **Companion GitHub repository:** [`erdem-erdem/bitnet-distillation-experiments`](https://github.com/erdem-erdem/bitnet-distillation-experiments)
- **Blog post:** Coming soon.
- **Artifact file:** `q3-0p6b__b2__final.safetensors` (`421,762,288` bytes — 2-bit packed ternary linear layers + `bf16` embeddings/norms + `fp32` per-tensor scales)

---

## Model & Conversion Summary

| Property | Value |
|---|---|
| Base model | `Qwen/Qwen3-0.6B-Base` (28 layers, hidden `1024`, intermediate `3072`, 16Q/8KV heads, tied embeddings) |
| Weight quantization | Per-tensor absmean ternary `{-1, 0, +1}` (`BitLinear`) on all 7 projections per block (`q, k, v, o, gate, up, down`) |
| Activation quantization | Per-token absmax INT8 at every `BitLinear` input |
| Architecture edit (Stage 1) | `SubLN` (RMSNorm, weight init `1`) inserted before `o_proj` and `down_proj` |
| Kept 16-bit | Tied embeddings / LM head (`~311 MB`), RMSNorm, Q/K norm, SubLN, KV cache |
| Stage 2 (continued PT) | `300M` tokens, decontaminated `HuggingFaceFW/fineweb-edu` (`sample-10BT`), seq len `512`, global batch `64`, `lr=2e-5` |
| Stage 3 (MNLI distillation) | Full MNLI train (`392,702` examples, 2 epochs = `24,542` steps, global batch `32`, `lr=2e-5`), teacher = 16-bit `P-SFT`, `L = L_CE + 10 * L_LD(tau=5) + 1e5 * L_AD(layer=27, split_heads=8, temp=5.0)` |
| Footprint | **`421.8 MB`** on disk vs `1,192.1 MB` 16-bit parent (**`2.83×`** whole-model, **`8.00×`** ternary layers) |
| K1-vs-K2 Parity (H100) | **`pass: true`**, `weight_identity: true`, **`max_abs_logit_diff: 0.0`** across `4,096` positions |

---

## Evaluation Results (Remote H100, Single Seed `20261207`)

### MNLI Accuracy (Label-Token Framing: ` yes` / ` maybe` / ` no`)
| Arm | Description | Path | MNLI-m | MNLI-mm |
|---|---|---|---:|---:|
| `P-SFT` | 16-bit fine-tuned teacher | `k0` | `87.58%` | `87.86%` |
| `E` | 16-bit control (same SubLN + 300M S2 + distillation) | `k0` | `88.03%` | `88.13%` |
| **`B2` (this model)** | **BitDistill W1.58A8 (SubLN + 300M S2 + distillation)** | `k1` | **`85.52%`** | **`85.56%`** |
| `B1` | Naive BitNet-SFT W1.58A8 (no SubLN, no S2, no distill) | `k1` | `76.79%` | `77.30%` |
| `PTQ-0(P-SFT)` | Uncalibrated absmean PTQ | `k1` | `32.11%` | `32.17%` |
| `PTQ-1(P-SFT)` | 1-scalar-per-tensor calibrated PTQ | `k1` | `33.64%` | `33.59%` |

### General-Ability Check (Stage-2 vs Final Task-Specialized Checkpoint)
- **After Stage 2 (`B2-s2`, before MNLI):** WikiText-2 PPL `46.53`, C4 PPL `45.03`, ARC-Easy `45.96%`, PIQA `61.75%`, HellaSwag `34.52%`, WinoGrande `50.67%`, LAMBADA `26.06%`, MMLU `22.93%`.
- **After Stage 3 (`B2-final`, this checkpoint):** Specialized to MNLI label tokens; open-text perplexity collapses (`WT2 1.57e9`, `C4 1.42e9`), matching the same specialization collapse seen in the 16-bit control `E-final` (`WT2 2.06e6`). **Do not use this checkpoint as a general-purpose chat/text-generation model.**

---

## Prompt Format & Usage

This checkpoint is packaged in the repository's custom 2-bit packed `.safetensors` format (bit-identical to `k1` fake-quant). Load or convert it using the official companion repository ([`erdem-erdem/bitnet-distillation-experiments`](https://github.com/erdem-erdem/bitnet-distillation-experiments)):

```bash
# Prepare HuggingFace-layout checkpoint for BitNet llama.cpp (I2_S) conversion:
python -m scripts.gguf.prepare_hf --packed results/export/q3-0p6b__b2__final.safetensors --out build/hf_b2
```

MNLI prompt template used during training and evaluation:
```text
Premise: {premise}
Hypothesis: {hypothesis}
Does the premise entail the hypothesis? Answer (yes, maybe, no):
```
Predicted label tokens: `" yes"` (entailment), `" maybe"` (neutral), `" no"` (contradiction).

---

## Limitations & License
- **Task-specific:** Trained exclusively for MNLI in Stage 3; general language modeling ability is not preserved after Stage 3.
- **Reduced Stage 2 & single seed:** Trained with `300M` Stage-2 tokens (vs `10B` in the paper) and a single seed (`20261207`); results reflect this run only.
- **License:** Derived from `Qwen/Qwen3-0.6B-Base` (**Apache-2.0**). Companion code is MIT-licensed.
