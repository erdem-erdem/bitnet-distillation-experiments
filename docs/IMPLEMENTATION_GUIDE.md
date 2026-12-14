# IMPLEMENTATION GUIDE

For the coding agent. Authority: `docs/SPEC.md` first, then this guide. This guide was filled when the scene was built
(module 04); after that this file changes only through logged decisions.

## 1. Working rules
1. Read `progress/STATUS.md`, then `docs/SPEC.md`, this guide, `docs/SCENARIOS.md`, `progress/DECISIONS.md`.
2. Work the TODO top to bottom. Mark `[~]` on start, `[x]` only after verification, and refresh the dashboard in the same step.
3. Write the test first for risky code. Verify with a real run on a tiny case before ticking.
4. Fail loudly: no fallback that hides a failure. A documented `NA` with a reason is the only exception.
5. Never invent a number. Read constants from the installed library or the primary source; log how you read them.
6. Never select anything (checkpoint, hyperparameter, arm) with the metric you will report.
7. Deviations and decisions go to `progress/DECISIONS.md` (DM-n) with the reason; surprises to `progress/LOG.md`.
8. Ask before: changing a locked decision, anything destructive, anything that spends remote compute, anything outward-facing.
9. Install dependencies without letting a resolver replace a working framework: dry-run first, use `--no-deps` where a resolve would upgrade it, and log the deviation.

## 2. Local versus remote

| Where | What | Why |
|---|---|---|
| Local (Windows PC, i7-14700K, 8 GB RTX 4060) | development, unit tests, tiny end-to-end dry runs, feasibility pilots | cheap, interactive |
| Remote (Linux machine with 2 H100 GPUs, operated by the user) | everything reported: baselines, main runs, headline evaluation | the measurement path that matches the shipped artifact |

**Placement rule.** Everything reported runs remote. The local pilot (task P3.6, gate G1) uses tiny models only: the 8 GB card cannot hold the 0.6B QAT training state
(fp32 latent weights, gradients and Adam, about 16 bytes per parameter, about 9.5 GB), so it measures software behaviour and numerics, not throughput of the real runs. Its numbers go to the LOG and the decision to DECISIONS.
**Remote protocol.** The agent has no SSH. For each remote task: give exact commands, expected outputs and pass
criteria (`docs/RUNBOOK.md`), mark the task `[!]` with the reason, continue other work. The user pastes outputs back or
returns the artifacts. Jobs are idempotent (a `.done` marker next to outputs); the environment is pinned once on the
remote machine and not changed afterwards.
**Pull-back allow-list.** Per-item sample vectors, run metadata, training logs, parity JSON, and the exported ternary B2 checkpoint (about 0.4 GB; needed locally for the I2_S conversion, the k1-versus-k3 parity on a trained model and the CPU measurements; task P7.10). Never raw harness logs or other weights.

## 3. Repository layout
```
configs/        models / tasks / training / experiments / stats / bench / validity (+ palette)
data/           manifests, baselines (cross-check only), train and val sets (git-ignored)
scripts/        common/ eval/ stats/ fig/ exp/ remote/ + progress.py hygiene_scan.py
tests/          unit tests; markers: net, remote (skipped by default)
docs/           SPEC IMPLEMENTATION_GUIDE SCENARIOS FIGURES RUNBOOK RESOURCES
progress/       STATUS TODO LOG DECISIONS
results/        master.csv (remote headline rows), local.csv (rows from the local PC, with device and path) and per-run folders (raw is git-ignored)
reports/        one report per experiment + summary
env/            requirements files (local, remote) and the remote lock
```
Repo-specific modules (all under `scripts/`):
```
quant/      weight and activation quantisers, STE, BitLinear
model/      SubLN insertion and layer conversion for HF Qwen3; export of a converted checkpoint
train/      data pipeline, Stage 2 and Stage 3 loops, losses, distributed wrapper
ptq/        PTQ-0 and PTQ-1
pack/       2-bit and 5-trit packers, unpackers, size counter
eval/       lm_eval wrapper, MNLI loop, perplexity windows, decontamination scan
bench/      efficiency harness (memory, timing, NVML energy), parity tests
gguf/       export to GGUF and the patches to the BitNet llama.cpp fork (patch files live in third_party_patches/)
```

## 4. Module specifications
For each module planned for this work, write: purpose, public interface, tests, definition of done. Mandatory ones:

### 4.1 `scripts/common` (ids, paths, config, schemas)
Run-key scheme from SPEC §6 with validating `run_key` / `parse_run_key`, the optional fields per row type, and `configs/validity.yaml` (the validity matrix); one place for every path; typed result rows with a `device` column.
Tests: round trip of every key; rejection of invalid keys and of every combination outside the validity matrix; two rows with different `bs`, `ctx`, `rep`, `tok` or `pair` never collide. DoD: no hardcoded path or key format anywhere else.

### 4.2 Core method module(s)
Each module below is written test-first and then reviewed twice (section 9).

**`quant/`**: `weight_quant(W) -> (Wq_ternary, s)` with `s = mean(abs(W))`, `Wq = clip(round(W/s), -1, 1)`; `act_quant(x)` per-token absmax INT8
(`scale = 127 / max(abs(x))`, clip to [-128, 127]); an autograd function with the straight-through estimator; `BitLinear` that wraps a linear layer
(latent 16-bit weight, fake-quant forward). Contract: bit-exact against the BitNet repo's reference rules on random and real tensors (the reference is
read from the cloned repo and logged). The contract fixes, and the log records with the source lines, each choice that changes results: **rounding mode** (round half to even as `torch.round`, versus half away from zero as C `roundf`; the reference's mode wins, and a test pins tie cases), **divide versus multiply by the scale** (they differ at ties), **statistics dtype** (fp32 for `mean(abs)` and `max(abs)`), **epsilon clamps** on the weight scale and on the activation scale (values read from the reference, never recalled), and whether the scale is **detached** (it is, in the additive STE form). With a detached scale no activation element is clipped (absmax guarantees |x_q| <= 127), so the gradient through the activation quantiser is the identity everywhere; for weights the clip range is stated and tested at the boundary. No hidden copy of the weight in the forward pass.
Tests: edge cases (all zeros, one outlier, tie values, the epsilon clamp), dtype behaviour (bf16 input, fp32 statistics), determinism.

**`model/`**: `convert_qwen3(model, ternary: bool, subln: bool)` replaces the 7 linear layers per block and inserts SubLN (RMSNorm, weight 1) at the two positions
of the SPEC; leaves embeddings, LM head, norms and Q/K norm untouched. Contract: with `ternary=False, subln=False` the forward equals the original model exactly;
with `subln=True` only the two norms are added; parameter count by name is asserted once. Export: `export_checkpoint(model)` returns a state dict with ternary weights
times scale plus norms, for the pack and GGUF paths. Tests: placement by module path, widths for 0.6B and 1.7B, equality to the original at the identity setting, the step-0 table of SPEC section 3.

**`train/`**: deterministic loader with a step-to-batch map and resume; Stage 2 (cross-entropy on the shared token list); Stage 3 (`L_CE + lambda*L_KL(tau) + gamma*L_attn`) with the
teacher P-SFT in eval mode and no gradient, attention-relation distillation at the paper's layer; precision policy (bf16 compute, fp32 latent weights and optimiser state);
`torchrun` over the two H100 cards, same code path on one card. Placement (SPEC D-14, section 8): Stage 2 uses both cards by data parallelism only if the pilot shows at least 1.7x scaling; Stage 3 runs one arm per card, two arms at a time, with global batch 32 and a data order that do not depend on card count. Contract: each loss term equals a naive reference (value and gradient; the exactness review, not the agent, breaks the circularity of a reference written from the same reading); the attention-relation loss is read from the paper on layer index, whether Q, K, V are taken after `q_norm`/`k_norm` and RoPE, how GQA (16 query versus 8 KV heads) enters the relation matrices, and the loss normalisation (which decides whether gamma = 1e5 is meaningful or explosive), each logged in `docs/PAPER_TRACE.md`; the relation is computed from a hook on that single layer so the other layers keep SDPA or flash attention; resume reproduces the curve; a 1-GPU and a 2-GPU run on a fixed seed agree within a stated tolerance (gloo-CPU logic is tested locally, the NCCL run is the remote task P3.14). Training-loss curves are logged for every arm (SCENARIOS Q2 optimisation clause). Optimisation targets (measured, not assumed): flash or SDPA attention, `torch.compile` where it
does not change numerics, fused cross-entropy, no host-device syncs in the step, gradient accumulation sized to the card, throughput in tokens per second logged.

**`ptq/`**: PTQ-0 and PTQ-1 as in SPEC 7.4, each implemented independently of `quant/` where the step-0 test needs it; per-layer output error; per layer the ratio s_PTQ1/s_PTQ0 and the fraction of weights whose ternary value differs; the B1 step-0 test against an independent PTQ-0 (SPEC section 3).

**`pack/`**: `pack_2bit`, `unpack_2bit`, `pack_5trit`, `unpack_5trit`; `count_bytes(model)` by component with an assertion that every parameter is counted once. Contract: the round trip is exact;
byte counts equal file sizes on disk within the container overhead.

**`eval/`**: `lm_eval` wrapper that asserts item counts, template settings and harness version, and that takes the converted model as an in-memory model object (no saved-and-reloaded copy that could differ); MNLI loop; perplexity on fixed windows (window length and stride relative to the training sequence length, and BOS handling, defined once in `configs/tasks.yaml` and shared with the llama.cpp perplexity of E3); decontamination scan (13-gram and containment) over the exact
Stage-2 token list, built in P1 because Stage-2 data waits for it; the noise re-evaluation (different batch composition); `stats/` reads `configs/stats.yaml` (bootstrap B, interval level, seed) and refuses to print arm differences before the threshold rule is recorded. Tests on synthetic data with known answers.

**`bench/`**: efficiency harness for k0, k1, k2 and (CPU) k3 with warm-up, repeats, medians and spread, framework memory counters, NVML total-energy counter delta around a timed run,
an idle-power baseline subtracted per cell, and a record of GPU model, form factor, clocks and power cap; parity tests (weight identity, then fp32 logit parity, SPEC 7.6) k1 vs k2 and k1 vs k3 on a fixed prompt set. Contract: a number is never written without its kernel path. K2 keeps only packed weights resident and unpacks one layer at a time. The timing protocol is in `configs/bench.yaml` and SPEC 7.6: same physical card, ABBA order across repeats, other card idle and recorded, fixed prompt set and generated-token count, static KV cache, eager or CUDA graphs the same for both paths with the choice logged, warm-up count and synchronisation points fixed.

**`gguf/`**: export script writing the ternary export to GGUF for the llama.cpp fork (`docs/BITNET_REPO_AUDIT.md` lists the work: seven tensor kinds missing from gguf-py, a Qwen3 converter subclass, the
FFN down-norm fix in the `qwen3` graph, a Windows build). Patches are stored as patch files against the pinned fork commit. Contract: logits parity with k1 (SPEC 7.6).

### 4.3 Run machinery
Deterministic data loading, resumable runs (latent state plus a `.done` marker), JSONL logs, fixed seeds.
Tests: a tiny-model run reproduces its loss curve after a resume.

### 4.4 Evaluation and statistics
Evaluation wrapper with assertions (item counts, template settings); `stats/` with paired comparisons from per-item
vectors; the master-table builder. Tests on synthetic data with known answers. Local development-engine rows never enter
the master table.

### 4.5 Figures and tables
Bilingual from the start (`docs/FIGURES.md`, `kits/bilingual`). A figure reads only the master table or a named data file.

### 4.6 Hygiene and progress tooling
`scripts/progress.py` (dashboard from TODO) and `scripts/hygiene_scan.py` (leak scan). Run the scan before every gate.

## 5. Phases, gates and definitions of done

| Phase | Content | Done when |
|---|---|---|
| P0 Scaffold | env, ids/paths/config, seeded code green, hygiene scan, markers | full test suite green, scan clean (gate G0) |
| P1 Inputs | models, data, tasks, manifests, licences | counts and hashes asserted and logged |
| P2 Core | the method's core module with parity to the standard implementation | parity measured, not assumed |
| P3 Run machinery and local pilot | loop, losses, tiny-model tests, local feasibility pilot | measured numbers logged; placement decided (gate G1) |
| P4 Export, baselines, eval, stats | the full measurement path on a tiny model end to end | dry run produces a master row |
| P5 Remote workflow | bundle, setup, env check, pull-back, runbook | every runbook command checked against the real scripts |
| P6 Remote pilot, baselines, gates | smoke, baselines, Q0 checks, pilot (no tuning step, D-07) | gate G2 (Q0 outcome), gate G3 (freeze: recipe, grid, SCENARIOS hash) |
| P7 Main runs | experiments in order of value | artifacts pulled back and unpacked |
| P8 Analysis | master table, scenario resolution, reports | each scenario table resolved with evidence |
| P9 Figures and tables | every planned figure in every language | clipping test passes in all languages |
| P10 Release prep | README, hygiene, licences, release tree | user pushes |

## 6. Pitfalls and things to verify (highest priority first)
1. **Constants recalled from memory.** Rules, formats, dtypes: read them from the installed library and log how. A plausible-looking formula can disagree with the library on several percent of elements.
2. **A control that is a no-op.** Work through step 0 of every arm.
3. **Measurement path differs from the shipped artifact.** Test parity before any headline number.
4. **Dependency resolver replaces the framework.** Dry-run installs.
5. **Contamination between training or calibration data and evaluation sets.** Check exact and near duplicates, and containment as well as similarity (a long document and a short item never reach a high Jaccard score).
6. **Selection on the reported metric.** There is no selection set and no tuning (D-07): no checkpoint, rate or arm is chosen with a reported number.
7. **Reused numbers from another environment.** Cross-check only; re-run baselines here.
8. **Stale dashboard.** Tick and refresh together; `progress.py --check` before every gate.
9. **Duplicate or tied tensors, hidden parameters.** Count parameters by name once and assert.
10. **Encoding.** Non-ASCII folder names on Windows; set `PYTHONIOENCODING=utf-8`; write files as UTF-8.
11. **Export that is not already ternary.** The runtime's I2_S writer keeps only the sign and the maximum of a tensor as the scale; it must receive `scale * {-1,0,+1}`, not latent weights.
12. **A silently ignored norm.** The fork's `qwen3` graph applies the FFN down-projection norm only when a gate-input norm exists; with SubLN alone it is skipped and logits are wrong but plausible. The parity test must catch it.
13. **SubLN is not an identity at step 0.** RMSNorm rescales activations, so E and B2 start away from P; do not compare them with P at step 0.
14. **Tied embeddings.** Qwen3-0.6B ties the LM head to the embeddings (to verify from its config); count and store them once; check 1.7B's setting from its config.
15. **Fake-quant is not the shipped model.** Accuracy comes from k1; the packed model must reproduce it (parity), including per-token activation quantisation.
16. **Learning-rate mismatch between 16-bit and ternary arms.** No search is allowed (D-07); use the same documented rule for all arms and state it.
17. **Contamination asymmetry.** Stage-2 text reaches B2-S2 and E-S2 but not P or the PTQ arms; read B2-S2 against E-S2.
18. **Throughput numbers reused across sizes.** 0.6B and 1.7B are measured separately in the pilot.
19. **Two cards.** Data parallelism over both cards pays only if the pilot shows it (Stage 2: at least 1.7x; Stage 3 with short sequences usually does not, so run one arm per card); use one card for timing with the other idle; record which, and `nvidia-smi topo -m`. A multi-GPU run is not bit-identical to a single-GPU run; compare within a stated tolerance, and keep global batch and data order independent of card count.

## 7. Testing strategy
Unit tests for pure functions (numerics, parsing, ids, stats). A tiny random model for the end-to-end dry run. Markers
`net` and `remote` for tests that need the network or the remote machine; both are skipped by default. Regression tests pin
numbers that were verified against the real library. Run the full suite before every gate.

## 8. When something breaks
Stop and diagnose. Do not loosen a check to make it pass. Record what failed, what you tried, and what you found in
`progress/LOG.md`; if a locked decision is in the way, mark the task `[!]`, add an open question and ask.

## 9. Code review protocol (D-13, DM-23)
Critical code (`quant/`, `model/`, `train/`, `ptq/`, `pack/`, `bench/`, `gguf/`) is reviewed by a fresh reviewer who did not write it and has no history with it. Two reviews per module, in this order, before the module is used on remote hardware:
1. **Exactness to the paper's method.** The reviewer gets `docs/PAPER_TRACE.md`, the paper PDF and the code, and checks every row: formula, placement, hyperparameter, loss term, layer choice, data handling. Every mismatch is a finding; every row without a code reference or test is a finding.
2. **Quality and optimisation for our goals.** Correctness under bf16, determinism and resume, memory and throughput on the target cards (measured numbers, not opinions), reproducibility, test quality, silent-failure paths, and the efficiency of the measurement harness.
Reports are saved unedited in `reviews/` (named `<module>_exactness_<n>.md` and `<module>_quality_<n>.md`) and logged in `docs/REVIEWS.md`. Each finding is fixed, accepted with a written reason, or rejected with evidence; the user decides disputed items. The agent does not argue a finding away without evidence.
