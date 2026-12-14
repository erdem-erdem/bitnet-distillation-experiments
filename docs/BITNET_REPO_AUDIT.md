# BitNet repo audit from source, and the use / develop inventory

Read 2026-12-07 by the agent, from source files fetched into a scratch folder outside this project (not shipped, nothing built or run). It replaces the page-summary audit of 2026-12-04 where the two differ (section 3).

## 1. What was read

| Item | Version read | How |
|---|---|---|
| `microsoft/BitNet` main | commit `0b341e5` (committer date 2026-07-27), 81 files | shallow clone, files read |
| llama.cpp fork pinned by the repo (`isHuangXin/llama.cpp`, branch `release-bitnet-embedding-0.6b-270m`) | commit `390c307`, the submodule SHA in the repo | files fetched by URL at that SHA (a full submodule checkout failed on Windows path length) |

Files read in full or in the relevant part: `gpu/model.py`, `gpu/bitnet_kernels/{compile.sh,bitnet_kernels.cu}`, `src/ggml-bitnet-mad.cpp` (`quantize_i2_s`), `utils/convert-hf-to-gguf-bitnet.py` (`BitnetModel`, `quantize_to_i2_s`), and in the fork `src/models/{bitnet,qwen3}.cpp`, `src/llama-arch.cpp`, `conversion/{bitnet,qwen}.py`, `ggml/src/ggml-cpu/{ggml-cpu.c,quants.c}`, `gguf-py/gguf/{constants,tensor_mapping}.py`.
Not read: `tune_gemm_config.py`, the `test_*.sh` scripts, `e2e_benchmark.py`, CMake files, the TL1/TL2 codegen. Not built, not run. Model dimensions of Qwen3 below are our recalled numbers until `config.json` is read at the pinned commit.

## 2. Verified from source

| # | Fact | Where |
|---|---|---|
| 1 | The GPU kernel handles **batch 1 only** (`M == 1`) and exactly 10 hard-coded (N,K) shapes; anything else prints "required ladder gemm kernel" and does not compute. None is a Qwen3 shape. | `gpu/bitnet_kernels/bitnet_kernels.cu` lines 4 to 35 |
| 2 | The GPU kernel is compiled for `compute_80` only (PTX). | `compile.sh` |
| 3 | The GPU Python model has `attn_sub_norm = RMSNorm(dim)`, squared ReLU, and `head_dim` as a separate argument. | `gpu/model.py` |
| 4 | `quantize_i2_s` takes the sign of each value and stores `max(abs(tensor))` as the single per-tensor scale; values under 1e-6 map to 0. So the input tensor must already be ternary times a scale; **the quantisation itself happens in Python, and our scale survives if we export `scale * {-1,0,+1}`.** | `src/ggml-bitnet-mad.cpp` lines 51 to 96 |
| 5 | The converter's `weight_quant` is per-tensor absmean: `s = 1/mean(abs(w)); round(w*s).clip(-1,1)/s`, per linear weight. Same rule as ours. `quantize_to_i2_s` accepts an `override_scale`. | `utils/convert-hf-to-gguf-bitnet.py` lines 666 to 700, 1055 to 1060 |
| 6 | CPU I2_S activations are quantised **per row (per token)**: `s = 127/absmax`, `round`, clip to [-128,127]. This is the W1.58A8 scheme. | `ggml/src/ggml-cpu/quants.c` line 1311; call site in `ggml-cpu.c` |
| 7 | I2_S needs the row length to be a multiple of 128 on x86 (64 on NEON). The generic type needs no per-shape code. | `ggml-bitnet-mad.cpp` (`QK_I2_S`) |
| 8 | **The fork's `qwen3` graph already has optional SubLN-style tensors**: `attn_output_norm_in` (size `n_head * head_dim`, applied to the attention output before `wo`), `ffn_down_norm_in` (size `n_ff`), and per-input norms for q, k, v, gate, up. They are `TENSOR_NOT_REQUIRED`. Q/K norm, RoPE and SiLU gating are the stock Qwen3 ones. | `src/models/qwen3.cpp` lines 48 to 54, 98 to 220 |
| 9 | **A quirk that matters to us:** `ffn_down_norm_in` is applied only inside the branch that runs when `ffn_gate_norm_in` exists. With only the two SubLN norms (no gate-input norm) the code takes the plain `build_ffn` branch and **ignores the down-projection norm**. | `qwen3.cpp` lines 183 to 215 |
| 10 | The tensor names exist in C++ (`blk.%d.attn_output_norm_in`, `blk.%d.ffn_down_norm_in`, ...), but **`gguf-py` in the fork has no entry for them**, and the Qwen3 converter has no handling, so no existing script writes them. | `llama-arch.cpp` lines 607 to 613; grep of `constants.py`, `tensor_mapping.py`, `conversion/qwen.py` found none |
| 11 | The `bitnet` graph in the fork asserts `wq`, `wo` of shape `{n_embd, n_embd}` and has no Q/K norm, so it does not fit Qwen3 (query width 2048 against hidden 1024 at 0.6B, our recalled numbers). `qwen3` is the right arch to extend. | `src/models/bitnet.cpp` |
| 12 | No training or QAT code in main. | repo tree |

## 3. Corrections to the 2026-12-04 summary audit

| Earlier statement (from page summaries) | Now |
|---|---|
| "No arch combines Qwen3 and sub-norms; needs a new or modified arch" | The `qwen3` arch already carries the optional norm tensors (fact 8). Remaining work is smaller: converter names, the FFN-branch fix (fact 9), tests |
| "Check whether I2_S uses absmean or absmax of the weights" | Resolved: it stores the max of an already-ternary tensor; the absmean happens before, in Python (facts 4 and 5) |
| "TL2 per-tensor activation quantisation, granularity unverified" | Not relevant to the chosen path; I2_S is per token (fact 6) |
| "GPU kernel: 10 shapes, sm_80" | Confirmed, and it is batch 1 only (facts 1 and 2) |
| "FFN hard-coded to SiLU, bug #602" | True of the `bitnet` graph; the `qwen3` graph is SiLU-gated like Qwen3 itself, so it does not hurt us |

## 4. Inventory: what exists, what we do, what we write

| Area | Status | Item | Note |
|---|---|---|---|
| Training | **We write** | Ternary linear with absmean weights, per-token INT8 activations, STE; SubLN insertion; Stage-2 continued pre-training; Stage-3 CE + logits-KL + attention-relation distillation; data pipeline; checkpointing | Nothing usable exists (no code in main; PR #382 unread and unreviewed). Under the critical-work rules (DM-6). The converter's `weight_quant` is a cross-check for our quantiser |
| Training | Use | PyTorch 2.5.1+cu121, transformers 5.5.4, datasets 4.4.1, safetensors 0.7.0, accelerate 1.15.0 (already installed locally) | Local versions differ from the latest on PyPI (plan pins the installed ones; the remote box is checked separately) |
| Evaluation | Use | `lm_eval` 0.4.13 (installed locally), HF datasets | Prompts and metrics frozen in module 03/04 |
| Evaluation | **We write** | MNLI fine-tune and eval loop; perplexity windows; paired bootstrap; decontamination scan; noise re-evaluation | |
| Export | **We write (small)** | Export script: per-linear weights as `scale * {-1,0,+1}` (fp16 or f32), SubLN weights, Q/K norm, embeddings; packed 2-bit and 5-trit writers for the E1 size counts | Two different things: the GGUF route for the runtime, our own packing for exact size tables |
| Export | **We write (small)** | gguf-py: add the 7 `*_norm_in` tensor kinds and the HF name mapping; a Qwen3 converter subclass that writes them and applies the per-tensor ternary export | The base converters and `gguf` 0.19.0 exist; this adds the missing names |
| Runtime graph | **We patch (small)** | Fork `qwen3.cpp`: apply `ffn_down_norm_in` also when `ffn_gate_norm_in` is absent (fact 9) | A few lines; risk is silent: a missing norm gives wrong logits, so the parity test (DM-14) must cover it |
| Runtime kernel | Use | I2_S storage and CPU matmul (AVX2/AVX512/NEON, per-token activations), `llama-quantize` to I2_S | Generic, no per-shape code. Our recalled Qwen3 dims divide by 128 |
| Runtime tools | Use (unread) | `utils/e2e_benchmark.py`, `test_perplexity.py`, `test_power.sh`, `run_inference.py` | Present in the repo; contents not read; check before relying on them |
| Build | **We set up** | Windows toolchain: cmake, clang/LLVM and VS Build Tools | Local PC has none of cmake, clang, cl, ninja, nvcc (checked). Needs a user install and a dry run |
| GPU kernel | **Not used** (DM-21) | BitNet `gpu/` W2A8 kernel | Batch 1 only, 10 shapes, compute_80 PTX, A100 only |
| GPU measurement | **We write** | K0 (bf16) and K2 (unpack then dense) harness; memory counters; timing; NVML energy logger | No ready-made kernel path (above) |
| Parity | **We write** | Logits parity: PyTorch fake-quant (K1) against packed (K2) against llama.cpp I2_S, on fixed prompts | Tolerances stated beforehand (DM-14); the CPU path has per-token INT8 activations like ours, so a tight match is expected but not assumed |
| Hardware seen | Info | Local: i7-14700K, 31.6 GB RAM, RTX 4060 8 GB (compute 8.9), Python 3.11. AVX2 availability on this CPU is expected, not yet checked | |

## 5. What this changes in the plan

- OI-10 option 1 is smaller than first thought: no new architecture, a missing-name patch in gguf-py, a converter subclass, a small graph fix, and a Windows build.
- Biggest silent risks: fact 9 (norm ignored) and fact 4 (export must hand over an already-ternary tensor).
- Open to verify before the work starts: Qwen3 `config.json` dimensions; AVX2 on the local CPU; that `llama-quantize` accepts `qwen3` tensors for I2_S (the 1-D norms and embeddings stay float); whether the build works on Windows.
