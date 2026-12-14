# RESOURCES: what the work uses

Status: **USE** in the plan · **REUSE** exists from earlier work · **CONDITIONAL** only if the stated condition holds ·
**NOT USED** considered and rejected (keep the row and the reason).

Licence facts below were read on 2026-12-03 from the Hugging Face dataset cards (YAML and card text) and PyPI by a
subagent, then recorded here; the read date is the session date. Model licences were read earlier (module 01).

## Models

| Resource | Status | Note (role, licence, why) |
|---|---|---|
| Qwen3-0.6B (base) | USE | Main model, full design. Apache-2.0 per its Hugging Face card (module 01). The paper's own model family |
| Qwen3-1.7B (base) | USE | Parent and PTQ arms; conversion only if budget remains (A1, DM-6). Apache-2.0 per card |
| Qwen3-4B | NOT USED | In the paper, but L-5 allows it and 15 H100-hours do not cover a conversion; not asked for |
| Qwen3.5 series | NOT USED | Not chosen by the user (DM-5); Gated DeltaNet layers would need different SubLN placement and have no paper support |
| Gemma 4 series | NOT USED | Not chosen by the user (DM-5); embedding-heavy (E2B/E4B), not in the paper |
| LFM3-1.7B-Base | NOT USED | Not chosen by the user (DM-5); LFM Open License v1.0 limits free commercial use above USD 10M revenue; hybrid conv/attention layout not covered by the paper |

## Data and benchmarks

| Resource | Status | Note (role, licence, split, contamination risk) |
|---|---|---|
| MNLI via `nyu-mll/glue` (config mnli) | USE | Main task. Train 392,702; validation_matched 9,815; validation_mismatched 9,832 (card). Licence field `other`; card says to follow the original datasets' licences, so redistribution terms are not verified. Report on validation sets (test labels are hidden). Contamination with Qwen3 pre-training unknown |
| Falcon RefinedWeb (`tiiuae/falcon-refinedweb`) | NOT USED | The paper's Stage-2 corpus. User chose FineWeb (or its edu version) instead (DM-7); ODC-By, page opens. The swap is a deviation in T2 |
| FineWeb-Edu (`HuggingFaceFW/fineweb-edu`) | USE | Stage-2 corpus (user, DM-7). ODC-By (card YAML). Condition checked on the remote box: a small streamed sample loads. Plain FineWeb is acceptable to the user if edu is a problem. Education-filtered text shifts the data mix; say so in T2 |
| WikiText-2 raw (`Salesforce/wikitext`) | USE | Held-out perplexity; test 4,358 rows. Licence conflict on the page: YAML CC BY-SA 3.0 and GFDL, card text CC BY-SA 4.0; cite both |
| C4 English (`allenai/c4`) | USE | Perplexity subset and, if needed, PTQ calibration text; calibration text must be disjoint from every eval text. ODC-By plus Common Crawl terms |
| HellaSwag (`Rowan/hellaswag`) | USE | Zero-shot. Card text: MIT |
| ARC-Easy (`allenai/ai2_arc`) | USE | Zero-shot. YAML CC BY-SA 4.0; the card's licensing section is empty |
| PIQA (`ybisk/piqa`) | USE | Zero-shot. Licence "unknown" on the card; we use it for evaluation only and do not redistribute it |
| WinoGrande (`allenai/winogrande`) | USE | Zero-shot. Licence not stated on the card; evaluation only |
| LAMBADA (`EleutherAI/lambada_openai`) | USE | Zero-shot. YAML tag MIT (card body text not read) |
| MMLU (`cais/mmlu`) | USE | Reported with its chance line. YAML tag MIT (card body text not read) |
| CNN/DailyMail | NOT USED | Second paper task; different metric and cost (OI-2 default) |
| Turkish NLI data | NOT USED | Turkish out of scope (A1); no ternary evidence for Turkish |

## Libraries and tools

| Resource | Status | Note (version to pin, what it is used for, fallback) |
|---|---|---|
| PyTorch | USE | Latest stable on PyPI 2026-12-03: 2.15.0 (uploaded 2026-10-28). Pin the version actually installed on the remote box and log it |
| transformers | USE | Latest on PyPI: 5.25.1 (2026-12-02), Apache-2.0. Pin the installed version. Its BitNet quantizer is documented as load-only for pre-quantized models ("can't be quantized on the fly"); `AutoBitLinear` exists in the source (`integrations/bitnet.py`) but is not named in the docs. We write our own QAT layers |
| lm-evaluation-harness (`lm_eval`) | USE | Latest 0.4.13 (2026-08-31), MIT, matches the external report. Task names, prompt formats and metrics are frozen in module 03 |
| Own implementation of the three BitDistill stages | USE | New code in the experiment repo, from the paper (DM-6); critical-work rules in PLAN section 3 |
| `microsoft/BitNet` (bitnet.cpp) | CONDITIONAL | Inference kernels (MIT): `gpu/` W2A8 dp4a kernel (10 hard-coded shapes, PTX for sm_80, A100 only), CPU I2_S (generic) and TL1/TL2 (per-model shapes, Windows TL2 build broken). Runs none of our shapes or SubLN-Qwen3 as is; used for K3 only after the work in OI-10 (audit read 2026-12-04, through summaries). No training code in main |
| llama.cpp BitNet fork at commit `390c307` (pinned by `microsoft/BitNet`; I2_S, `qwen3` graph with optional SubLN-style tensors) | USE (DM-21), with the patches listed in `BITNET_REPO_AUDIT.md` section 4 | TQ1_0/TQ2_0 are not used. Fork read from source 2026-12-07, not built or run. Earlier row text: | CPU ternary storage types exist; no arch combines Qwen3 with sub-norms, so a small arch and converter change is needed (OI-8). Row-size divisibility by 256 for Qwen3 dimensions not checked |
| BitBLAS | NOT USED (DM-9) | W2A8 GPU kernels, MIT, Ubuntu only, archived 2026-02-24, tested list excludes H100 (OI-8). Not usable on the Windows PC |
| NVML energy counter | USE | `nvmlDeviceGetTotalEnergyConsumption` delta around a timed run; GPU board only. Same call works on the local NVIDIA GPU |
| BitNet Distillation PR #382 | NOT USED | Open, unmerged, 5,225 files; only read for reference (FLAGS F-1) |
| `sabdulmajid/BitNet` fork | NOT USED | Independent, single-author, paper-inspired, not equivalent; may be cited, not used as code |
| CAT-Q and other multi-epoch PTQ-QAT methods | NOT USED | 60-epoch-class cost does not fit 15 H100-hours; A1 pre-registers one simple calibrated PTQ variant |

## Existing assets

| Resource | Status | Note (cross-check only unless re-run in the same environment) |
|---|---|---|
| Paper numbers (MNLI 88.01 / 74.09 / 88.17 at 0.6B, Table 1) | REUSE | Cross-check only; our setup differs (tokens, hardware, corpus), so no row is compared as equal |
| RoleQ Table 2 perplexities (PTQ at 0.6B and 1.7B) | REUSE | Cross-check for the PTQ arms only; our own numbers are the ones reported |
| Earlier posts, data, baselines | none | Nothing exists from earlier work |

## Hardware

| Resource | Status | Note |
|---|---|---|
| Windows PC, 8 GB VRAM GPU | USE | Development, exactness tests, tiny runs, footprint counting, CPU runtime test (Q6) |
| Linux machine with 2 H100 cards operated by the user | USE | Headline runs, 15 GPU-hour budget summed over both cards (O-1); the agent cannot reach it |

## Licence and terms check

| Item | Licence / terms | Read on (date) | Allowed use |
|---|---|---|---|
| Qwen3 0.6B / 1.7B | Apache-2.0 | module 01 (2026-12-01) | Use, convert, publish derived checkpoints (to be confirmed at module 10, O-4) |
| MNLI (GLUE) | `other`; original dataset licences apply | 2026-12-03 | Evaluation and fine-tuning; no redistribution of data |
| RefinedWeb / FineWeb-Edu / C4 | ODC-By (+ Common Crawl ToU) | 2026-12-03 | Training with attribution; no data shipped |
| WikiText-2 | CC BY-SA 3.0 / GFDL (YAML), CC BY-SA 4.0 (text) | 2026-12-03 | Evaluation; no data shipped |
| PIQA, WinoGrande | unknown / not stated | 2026-12-03 | Evaluation only, no redistribution |
| lm-eval, transformers, torch | MIT; Apache-2.0; Apache-2.0 AND BSD/MIT | 2026-12-03 | Use as dependencies |

Not verified: dataset terms behind the cards' "other"/"unknown" entries; LAMBADA and MMLU card body text; whether a RefinedWeb
download works.
