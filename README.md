# bitnet-distillation-experiments

Official repository for ternary (**W1.58A8**) distillation of **Qwen3-0.6B-Base** (full design) and **Qwen3-1.7B-Base** (parent, P-SFT, and PTQ baselines) following the **BitNet Distillation (BitDistill)** method ([arXiv 2510.13998v1](https://arxiv.org/abs/2510.13998v1)), measuring footprint, kernel-path efficiency, MNLI accuracy, and general ability against the 16-bit parent (`P`), fine-tuned 16-bit teacher (`P-SFT`), an equal-training 16-bit control (`E`), naive ternary QAT (`B1`), and post-training ternarization (`PTQ-0`, `PTQ-1`).

- **GitHub repository:** [`erdem-erdem/bitnet-distillation-experiments`](https://github.com/erdem-erdem/bitnet-distillation-experiments)
- **Hugging Face model (packed 2-bit `Qwen3-0.6B` BitDistill B2):** [`erdem-erdem/qwen3-0.6b-bitdistill-w1.58a8-mnli`](https://huggingface.co/erdem-erdem/qwen3-0.6b-bitdistill-w1.58a8-mnli) (model card in [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md))
- **Blog post:** Coming soon.

---

## Method Summary

Implemented from the paper (`docs/PAPER_TRACE.md` maps all 29 paper elements to code and tests; independent exactness and quality reviews are saved unedited in `reviews/`):

1. **Stage 1 — Architectural refinement (SubLN + BitLinear):**
   - Replace all 7 linear projections per transformer block (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) with W1.58A8 `BitLinear` layers (per-tensor absmean ternary weights `{-1, 0, +1}` + per-token absmax INT8 activations + straight-through estimator over FP32 master weights).
   - Insert RMSNorm (`SubLN`, weight initialized to `1`) immediately before `o_proj` and `down_proj`.
   - Embeddings, tied LM head, norms, Q/K norms, SubLN weights, and KV cache remain 16-bit.
2. **Stage 2 — Continued pre-training (`B2` and equal-budget 16-bit control `E`):**
   - `300M` tokens per arm (`512`-token chunks, global batch `64`, `lr = 2e-5`, cosine schedule) from a shared, decontaminated FineWeb-Edu (`sample-10BT`) token list (`500,364,118` tokens built, `547 / 487,424` docs dropped via 13-gram + containment scan against all eval sets).
3. **Stage 3 — Task fine-tuning & distillation on MNLI (`P-SFT`, `B1`, `B2`, `E`):**
   - Full MNLI train split (`392,702` examples, label-token framing ` yes` / ` maybe` / ` no`, `2` epochs = `24,542` steps, global batch `32`, `lr = 2e-5`, linear schedule, `bf16` autocast + `fp32` master weights).
   - `B2` and `E` distill from `P-SFT` with `L = L_CE + 10 * L_LD(tau=5) + 1e5 * L_AD` (Algorithm 1 attention-relation distillation at layer 27, `split_heads = 8`, `relation_temperature = 5.0`).

Key departures from the paper (documented in `docs/PAPER_TRACE.md` and `progress/DECISIONS.md`): reduced Stage-2 token budget (`0.3B` vs `10B`), FineWeb-Edu corpus, fixed recipe without greedy hyperparameter search (`DM-13`), single seed (`20261207`), 2×H100 hardware, restricted 3-way label-token scoring alongside unrestricted argmax, and `bf16` autocast with `fp32` master weights.

---

## Headline Results (Remote 2×H100, `19.997` GPU-hours)

> **Uncertainty note:** One seed; all comparisons are **in this run**. Evaluation-item noise is covered by paired bootstrap; training-seed variance is unmeasured. Headline accuracy/perplexity comes from the `k1` fake-quant path after **bit-identical** `k1 == k2` parity (`max_abs_logit_diff = 0.0`) passed on H100.

### 1. MNLI Accuracy (`validation_matched` / `validation_mismatched`)
| Model | Arm | Stage | Path | MNLI-m | MNLI-mm |
|---|---|---|---|---:|---:|
| `Qwen3-0.6B` | `P-SFT` (16-bit teacher) | `final` | `k0` | `87.58%` | `87.86%` |
| `Qwen3-0.6B` | `E` (16-bit control: SubLN + S2 + distill) | `final` | `k0` | `88.03%` | `88.13%` |
| `Qwen3-0.6B` | **`B2` (BitDistill 1.58-bit)** | `final` | `k1` | **`85.52%`** | **`85.56%`** |
| `Qwen3-0.6B` | `B1` (naive BitNet-SFT 1.58-bit) | `final` | `k1` | `76.79%` | `77.30%` |
| `Qwen3-0.6B` | `PTQ-0(P-SFT)` (uncalibrated) | `ptq` | `k1` | `32.11%` | `32.17%` |
| `Qwen3-0.6B` | `PTQ-1(P-SFT)` (1-scalar calibrated) | `ptq` | `k1` | `33.64%` | `33.59%` |
| `Qwen3-1.7B` | `P-SFT` (16-bit) | `final` | `k0` | `88.83%` | `89.30%` |
| `Qwen3-1.7B` | `PTQ-0(P-SFT)` | `ptq` | `k1` | `31.85%` | `31.82%` |
| `Qwen3-1.7B` | `PTQ-1(P-SFT)` | `ptq` | `k1` | `32.85%` | `33.12%` |

### 2. General Perplexity & Zero-Shot Suite (`lm_eval`)
| Model | Arm | Stage | Path | WT2 PPL | C4 PPL | HellaSwag | ARC-E | PIQA | WinoGrande | LAMBADA | MMLU |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.6B` | `P` | `base` | `k0` | `17.19` | `22.23` | `53.75%` | `57.95%` | `69.86%` | `58.72%` | `54.32%` | `50.58%` |
| `0.6B` | `E` | `s2` | `k0` | `21.17` | `25.26` | `50.78%` | `62.92%` | `68.50%` | `56.59%` | `48.61%` | `42.96%` |
| `0.6B` | `B2` | `s2` | `k1` | `46.53` | `45.03` | `34.52%` | `45.96%` | `61.75%` | `50.67%` | `26.06%` | `22.93%` |
| `0.6B` | `E` | `final` | `k0` | `2.06e6` | `1.82e6` | `28.29%` | `29.00%` | `52.99%` | `53.12%` | `0.02%` | `23.24%` |
| `0.6B` | `B2` | `final` | `k1` | `1.57e9` | `1.42e9` | `27.66%` | `28.03%` | `51.90%` | `52.80%` | `0.02%` | `24.63%` |
| `0.6B` | `PTQ-0(P)` | `ptq` | `k1` | `2.29e6` | `4.02e6` | `26.15%` | `25.13%` | `50.92%` | `48.54%` | `0.00%` | `23.91%` |
| `0.6B` | `PTQ-1(P)` | `ptq` | `k1` | `1.28e7` | `1.11e7` | `26.22%` | `26.64%` | `51.74%` | `49.01%` | `0.00%` | `25.43%` |
| `1.7B` | `P` | `base` | `k0` | `12.37` | `17.15` | `66.53%` | `68.52%` | `75.79%` | `64.40%` | `63.89%` | `60.53%` |
| `1.7B` | `PTQ-0(P)` | `ptq` | `k1` | `2.34e6` | `2.27e6` | `25.73%` | `25.04%` | `51.14%` | `48.15%` | `0.00%` | `24.97%` |
| `1.7B` | `PTQ-1(P)` | `ptq` | `k1` | `5.64e6` | `6.20e6` | `26.32%` | `25.25%` | `51.58%` | `51.70%` | `0.00%` | `24.48%` |

### 3. Footprint & Bit-Identical Parity (`K1 == K2`)
- **`Qwen3-0.6B` footprint:** `1,192.1 MB` (16-bit `P`) -> **`421.8 MB`** packed 2-bit on disk (`2.83×` whole-model, `8.00×` ternary layers; `311 MB` remains in tied 16-bit embeddings). At 5-trit/byte (`1.6 bpw`): `2.98×` whole-model, `10.00×` ternary layers.
- **`Qwen3-1.7B` footprint:** `3,441.1 MB` (16-bit `P`) -> **`975.4 MB`** packed 2-bit (`3.53×` whole-model).
- **Parity on H100:** `pass: true`, `weight_identity: true`, `max_abs_logit_diff: 0.0` across `4,096` positions for `0.6B ptq0-p`, `0.6B b2 final`, and `1.7B ptq0-p`.
- **E2 efficiency (H100, 1 card, second card idle):** `k2` unpack-then-dense is an upper bound on a native ternary runtime (slower than `k0` bf16 dense on GPU, as expected without fused ternary GPU kernels; `bs=64, ctx=8192` OOMed on all 4 configs and is recorded as `NA`).

---

## Repository Layout
- `docs/`: `SPEC.md` (locked design), `SCENARIOS.md` (pre-registered reading rules), `PAPER_TRACE.md`, `RUNBOOK.md`, `HF_MODEL_CARD.md`.
- `configs/`: `models.yaml`, `recipe.yaml`, `tasks.yaml`, `bench.yaml`, `validity.yaml`, `stats.yaml`.
- `scripts/`: `quant/`, `model/`, `train/`, `ptq/`, `pack/`, `bench/`, `decon/`, `eval/`, `exp/`, `gguf/`, `remote/`.
- `tests/`: unit tests covering quantizers, STE, SubLN placement, losses, packing, parity, PTQ, and recipe guards.
- `reviews/`: unedited exactness and quality reviews (`paper_exactness_1.md`, `all_quality_1.md`).
- `progress/`: `DECISIONS.md`, `STATUS.md`, `TODO.md`, `LOG.md`.
- `reports/`: remote execution issue notes (`remote_issue_1.md`, `remote_issue_2.md`).

---

## Reproduce
```bash
# 1. Setup (Linux, 2 x H100)
bash scripts/remote/setup_remote.sh
source .venv/bin/activate

# 2. Tests
python -m pytest -q

# 3. Full experiment pipeline (see docs/RUNBOOK.md for exact sequence & ledger commands)
python -m scripts.exp.build_inputs --model q3-0p6b --stage2-tokens 500000000 --scan-lm-eval
python -m scripts.exp.run train-psft --model q3-0p6b
python -m scripts.exp.run train-b1 --model q3-0p6b
torchrun --nproc_per_node=2 -m scripts.exp.run train-s2 --model q3-0p6b --arm b2 --tokens 300000000
python -m scripts.exp.run train-s3 --model q3-0p6b --arm b2
python -m scripts.exp.measure parity --model q3-0p6b --arm b2 --stage final
python -m scripts.exp.export --model q3-0p6b --arm b2 --stage final
python -m scripts.exp.verify_results
```

---

## Scope & Limitations
- One seed (`20261207`), one model family (`Qwen3`), reduced Stage-2 token budget (`300M` vs paper's `10B`), and single-task Stage-3 MNLI fine-tuning (which collapses open-text perplexity in both 16-bit `E` and ternary `B2`).
- Efficiency measurements always carry their kernel path (`k0`, `k1`, `k2`, `k3`); `k2` is an unpack-then-dense upper bound, not a native GPU ternary kernel.

## License
Code in this repository is licensed under the **MIT License** ([LICENSE](LICENSE)). Underlying Qwen3 base model weights remain subject to their **Apache-2.0** license, and datasets/benchmarks retain their respective licenses.
