# TODO (live)

Marks: `[ ]` todo · `[~]` in progress · `[x]` done and verified · `[!]` blocked (reason on the next line + DECISIONS.md) ·
`[-]` dropped (say why). Owner tags: *(agent)* · *(user)* decision/approval · *(user-remote)* runs on the user's remote machine.
Task ids are stable; add new tasks with a new id instead of renumbering. Refresh the dashboard with
`python scripts/progress.py`. Details for each task: `docs/IMPLEMENTATION_GUIDE.md`.
The scene-building agent edits these generic tasks to match the plan (add tasks, never renumber).

## P0 — Scaffold and hygiene

- [x] P0.1 (agent) Read CLAUDE.md, SPEC, GUIDE, SCENARIOS, DECISIONS; write the understanding check in LOG.md (arms, why the control is what it is, what a headline number is, what the uncertainty statement means)
- [x] P0.2 (agent) Create the local environment, install requirements without letting a resolver replace the framework (dry-run first; the PC already has torch 2.5.1+cu121, transformers 5.5.4, lm_eval 0.4.13, gguf 0.19.0), record versions in LOG.md
- [x] P0.3 (agent) Implement `scripts/common/ids.py`, `paths.py`, `config.py`, `schemas.py` for the SPEC §6 scheme, with tests
- [x] P0.4 (agent) Make any seeded code green or remove it; every seeded file gets a status in `docs/SEEDED.md`
- [x] P0.5 (agent) Register pytest markers `net` and `remote`; skip them by default
- [x] P0.6 (agent) Confirm `scripts/hygiene_scan.py` runs and its test passes; scan clean
- [ ] P0.7 (user) Review SCENARIOS: structure, parity tolerances, the 1-point floor, the equivalence margin, the optimisation-matched margin and the primary comparisons (the minimum-difference rule stays open by design, D-10); the freeze is at G3
- [x] P0.8 (agent) Gate G0: full test suite green, hygiene scan clean, STATUS refreshed
- [x] P0.9 (agent) Open the paper PDF and fill `docs/PAPER_TRACE.md`: every formula, placement, hyperparameter and number with its page or table; mark rows the paper does not give. Log the paper version read
- [x] P0.10 (agent) Source every recipe value of SPEC section 5 (paper page, library, or a named proven setting); anything unsourced blocks the stage that needs it and goes to DECISIONS as an open question (O-6)
- [-] P0.11 (agent) Read the `config.json` of Qwen3-0.6B and 1.7B at the pinned commits (dimensions, tied embeddings, head_dim, base or post-trained, paper's choice) and log them; replace every recalled number in the docs (dropped: moved to P1.11, after the pins exist; DM-24)
- [ ] P0.12 (user) Install the Windows build toolchain (cmake, clang/LLVM, Visual Studio Build Tools) for the llama.cpp fork; confirm the CPU supports AVX2 (open question O-5)
- [ ] P0.13 (user) Answer O-1 (is the 15-hour budget summed over both cards? read in DM-24 as GPU-hours summed over cards; confirm before the pilot is designed)

## P1 — Inputs

- [x] P1.7 (agent) Pin exact repo ids, commits and dataset revisions in `configs/models.yaml` and `configs/tasks.yaml`; isolated environment with a constraints file; dry-run installs
- [~] P1.1 (agent) Fetch or build every model and dataset in `docs/RESOURCES.md`; pin revisions; record cards and licences
- [~] P1.2 (agent) Build evaluation inputs; assert item counts of the raw sets and log hashes; final counts after the scan (P1.9) are recorded again
- [-] P1.4 (agent) Rebuild any input used by earlier work and compare hashes; log match or mismatch (dropped: no earlier work to compare, RESOURCES; DM-24)
- [ ] P1.5 (agent) Tests: shapes, disjointness of train, calibration and evaluation data, determinism
- [ ] P1.6 (agent) Write `data/manifest.json` and `data/LICENSES.md`
- [~] P1.8 (agent) Build the Stage-2 token list from FineWeb-Edu (shard ids, token count, hash), shared by B2 and E; decide the C4 eval shard and the PTQ calibration shard, disjoint, ids recorded
- [x] P1.12 (agent) Decontamination scan code in `scripts/eval/decontam.py` (13-gram and containment) with synthetic tests of known overlaps; built here, not in P4.11, because Stage-2 data waits for it
- [~] P1.9 (agent) Run the scan on the exact Stage-2 tokens against every eval set; report rates; drop Stage-2 documents with hits first, then remove residual eval items for all arms before any eval number is read; record what was eliminated for the blog
- [ ] P1.3 (agent) Build the PTQ calibration set (disjoint C4 shard and MNLI training examples) after P1.9; decontaminate against evaluation sets (exact, near-duplicate and containment checks); counts into the manifest
- [x] P1.10 (agent) Fix the MNLI framing (head or label tokens, prompt, head precision) from the paper; record any deviation
- [x] P1.11 (agent) Read the `config.json` of Qwen3-0.6B and 1.7B at the pinned commits (dimensions, tied embeddings, head_dim, base or post-trained, the paper's choice), log them, and replace every recalled number in the docs (was P0.11)
- [x] P1.13 (agent) Write `configs/stats.yaml` (bootstrap B, interval level, seed), `configs/validity.yaml` (validity matrix, with its test), `configs/bench.yaml` (timing protocol), the fixed perplexity windows (length, stride, BOS) in `configs/tasks.yaml`, and the fixed prompt set for parity; all fixed before the first result

## P2 — Core method

- [-] P2.1 (agent) Implement the core module named in the SPEC, with its numerical contract written down (dropped: template leftover, merged into P2.6 to P2.8; DM-24)
- [-] P2.2 (agent) Unit tests for the contract: invariants, edge cases, toy examples with known numbers (dropped: template leftover, merged into P2.6 to P2.8; DM-24)
- [-] P2.3 (agent) Verify parity with the standard implementation on real data, reading the rule from the installed library; log the rule and how it was read (dropped: template leftover, merged into P2.6 to P2.8; DM-24)
- [ ] P2.4 (agent) Toy-example script that emits the data for the explanation figures
- [ ] P2.5 (agent) Explanation figures in every language (string table, clipping test)
- [x] P2.6 (agent) `scripts/quant/`: weight and activation quantisers, STE autograd function, BitLinear; bit-exact tests against the reference rules read from the BitNet repo
- [x] P2.7 (agent) `scripts/model/`: convert Qwen3 (ternary flag, SubLN flag); identity-setting equality to the original; placement and width tests for 0.6B and 1.7B; unique parameter count
- [x] P2.8 (agent) `scripts/pack/`: 2-bit and 5-trit packers, size counter by component, round-trip and disk-size tests
- [x] P2.9 (agent) Exactness review of quant, model and pack against `docs/PAPER_TRACE.md` and the paper (fresh reviewer); report saved unedited in `reviews/`; findings triaged
- [x] P2.10 (agent) Quality and optimisation review of quant, model and pack (fresh reviewer); report saved unedited; findings triaged

## P3 — Run machinery and local pilot (gate G1)

- [x] P3.1 (agent) Deterministic data loader with step-to-batch map and resume
- [x] P3.2 (agent) Losses or scoring functions, tested against naive implementations (value and gradient where relevant)
- [x] P3.3 (agent) Run loop: precision policy, accumulation, clipping, schedule, JSONL logs, checkpoints, `.done` markers, resume
- [x] P3.4 (agent) Tiny-model tests: loss decreases; a resume reproduces the curve; step-0 tests that need `ptq/` are in P4.18
- [x] P3.5 (agent) Local smoke run at reduced size (tiny model, both Stage 2 and Stage 3, on the 8 GB card)
- [x] P3.6 (agent) **G1 pilot**: measure peak memory and throughput locally on tiny models only (the 8 GB card cannot hold the 0.6B training state); log numbers; placement is remote for everything reported
- [ ] P3.7 (agent) Experiment-flow figure in every language
- [x] P3.8 (agent) `scripts/train/`: Stage-2 loop on the shared token list; Stage-3 loop with CE, logits-KL (tau from the paper) and attention-relation distillation; tests of each loss against a naive reference (value and gradient)
- [x] P3.9 (agent) `torchrun` data-parallel path for 2 H100 cards with the same code on one card; global batch 32 and data order independent of card count; 1-card versus 2-card logic tested locally on gloo-CPU with a tiny model
- [!] P3.14 (user-remote) NCCL 1-card versus 2-card loss agreement on a tiny model within the stated tolerance; record `nvidia-smi topo -m` and all-reduce time (runs at P6.2; reason: the local PC has one GPU)
- [ ] P3.10 (agent) Throughput optimisation with measurements (attention kernel, `torch.compile` where numerics are unchanged, fused loss, no host syncs, accumulation); tokens per second logged before and after
- [-] P3.11 (agent) Step-0 tests of SPEC section 3 (B1 equals Q0 loss, E distillation loss non-zero, B2 and E differ from P) (dropped: moved to P4.18, after `ptq/` exists; DM-24)
- [x] P3.12 (agent) Exactness review of train against the paper (fresh reviewer); report saved unedited; findings triaged
- [x] P3.13 (agent) Quality and optimisation review of train (fresh reviewer); report saved unedited; findings triaged

## P4 — Export, baselines, evaluation, statistics

- [x] P4.1 (agent) Export path from the run's state to the shipped artifact format; record library versions
- [-] P4.2 (agent) Baseline arms through their standard tools, same environment and inputs as the treatment (dropped: template leftover, merged into P4.10 and P4.11; DM-24)
- [-] P4.3 (agent) Control arm path (dropped: template leftover, merged into P4.10 and P4.11; DM-24)
- [ ] P4.4 (agent) Evaluation wrapper and parser (run-key to path map; engines; assertions kept)
- [-] P4.5 (agent) Secondary-metric path for every arm (e.g. divergence from the reference) (dropped: template leftover, merged into P4.10 and P4.11; DM-24)
- [x] P4.6 (agent) Master-table builder; between-arm paired comparisons from per-item vectors; tests on synthetic data
- [x] P4.7 (agent) Stage runners with `.done` markers: smoke, gate, pilot, baselines, run_stage, verify_results (no tuning runner, D-07)
- [x] P4.8 (agent) Local end-to-end dry run on a tiny model: run, export, evaluate, master row
- [ ] P4.9 (agent) Resolve every remaining row of `docs/SEEDED.md`
- [x] P4.10 (agent) `scripts/ptq/`: PTQ-0 and PTQ-1 (SPEC 7.4), per-layer output error, s_PTQ1/s_PTQ0 and fraction of changed weights per layer, log perplexity; an independent PTQ-0 for the step-0 test
- [x] P4.11 (agent) `scripts/eval/` and `scripts/stats/`: lm_eval wrapper with assertions and in-memory model, MNLI loop, perplexity windows from `configs/tasks.yaml`, paired bootstrap from `configs/stats.yaml`, noise re-evaluation with different batch composition, stats tool blinded until the rule is recorded; local rows to `results/local.csv`
- [x] P4.12 (agent) `scripts/bench/`: k0, k1, k2 efficiency harness (K2 packed-resident, per-layer unpack; ABBA order; timing protocol of `configs/bench.yaml`), NVML energy counter and idle baseline per cell, GPU state record; weight identity and fp32 logit parity k1 versus k2 on the fixed prompt set
- [ ] P4.13 (agent) `scripts/gguf/`: export script (ternary times scale), gguf-py names for the seven norm kinds, Qwen3 converter subclass, patch files against the pinned fork commit
- [ ] P4.15 (agent) Build the fork on the local PC after the toolchain is installed (P0.12); convert a tiny model and PTQ-0(P) at 0.6B to I2_S; fp32 logit parity k1 versus k3 by the SCENARIOS Q0 rule (a trained B2 later, P7.10); log the result or the reason for failure
- [ ] P4.14 (agent) Patch the fork's `qwen3` graph so the FFN down-projection norm is applied without a gate-input norm; write the test that catches the unpatched behaviour (needs the build of P4.15)
- [ ] P4.16 (agent) CPU measurements through the I2_S runtime on PTQ-0(P) first, then on the trained B2 when pulled back: memory, tokens per second, perplexity with the HF windows; parent in a 16-bit type, plus a Q8_0 parent row as context; rows to `results/local.csv`
- [x] P4.17 (agent) Exactness and quality reviews of ptq, eval, bench (gguf not written yet: reviewed with its own task at P4.13) (fresh reviewers); reports saved unedited; findings triaged
- [x] P4.18 (agent) Step-0 tests of SPEC section 3: B1 against an independent PTQ-0 per layer and on logits with identical head weights; E at Stage-2 step 0 equals P exactly with SubLN as identity (was P3.11; needs P4.10)
- [ ] P4.19 (agent) Efficiency protocol check on the local GPU: ABBA order, idle baseline per cell, eager versus CUDA graphs decision logged, K2 residency test on a tiny model

## P5 — Remote workflow

- [x] P5.1 (agent) `scripts/remote/make_bundle.py` (code, configs, docs, baselines, manifests; no models or results) with a size printout
- [x] P5.2 (agent) `setup_remote.sh` (venv; lock file written on the first green smoke)
- [x] P5.3 (agent) `check_env.py` (device, versions, serving-engine import, parity probe)
- [x] P5.4 (agent) `pull_artifacts.sh` (sample vectors, run metadata, logs, parity JSON; never raw logs or weights)
- [x] P5.5 (agent) Finalise `docs/RUNBOOK.md`: every command checked against the real scripts
- [x] P5.7 (agent) `scripts/remote/ledger.py`: GPU-hour ledger (wall x cards, `run`/`report`/`need`), test, RUNBOOK section 0, ledger in the pull-back (DM-13)
- [x] P5.8 (agent) `docs/REMOTE_AGENT_PROMPT.md`: prompt for a Claude Code agent on the H100 box (budget ledger, frozen code, stop points); copy in `outputs/05-build-run/`
- [ ] P5.6 (user) Review the runbook; confirm the remote machine is available and the budget

## P6 — Remote pilot, baselines and gates G2/G3

- [ ] P6.1 (user-remote) Transfer the bundle to the Linux 2xH100 machine; run setup and the environment check; paste the table back
- [ ] P6.2 (user-remote) Compatibility smoke: a few steps, export, a small evaluation
- [ ] P6.3 (user-remote) Baselines for every unit (full evaluation and secondary metric)
- [-] P6.4 (agent) Cross-check new baselines against earlier results (flip rate old versus new); log it (dropped: there are no earlier results to cross-check, RESOURCES; DM-24)
- [ ] P6.5 (user-remote) Pipeline gate: step 0 equals the standard baseline start; measurement path versus shipped artifact parity on a trained checkpoint
- [ ] P6.6 (user-remote) Pilot, funded at 1.0 GPU-hour: Stage-2 tokens per GPU-hour and Stage-3 steps per second with teacher, for 0.6B and 1.7B, on 1 and on 2 cards; all-reduce time and `nvidia-smi topo -m`; one eval pass; one efficiency cell (there is no tuning step, SPEC D-07)
- [ ] P6.7 (agent) **G2**: record the pipeline-gate outcome against the SCENARIOS rules (pass, or the stated fallback)
- [ ] P6.8 (agent) **G3**: freeze the recipe; rewrite the SPEC section 8 budget from measurements and apply its sizing rule and fallback order; record the SCENARIOS SHA-256 in DECISIONS.md and set the file read-only; note that the minimum-difference rule is an expected planned amendment
- [ ] P6.9 (user) Approve G3 and the main-run budget
- [ ] P6.10 (user-remote) Run the free noise-floor re-evaluation on P and on a pilot-quality ternary checkpoint (PTQ-0(P), or the pilot-run B2; the report names which), different batch composition, and bring the JSON back
- [ ] P6.11 (agent) Derive the candidate minimum-difference rules from the noise floor with the 1-point floor and list what each would label (R-06-16); the stats tool stays blinded; the user's choice is asked at P8.5, before arm differences are printed

## P7 — Main runs

- [-] P7.1 (user-remote) Run the experiments in order of value (one task per experiment; add tasks from the SPEC grid) (dropped: template leftover, merged into P7.4 to P7.9; DM-24)
- [ ] P7.2 (user-remote) Pull artifacts back
- [ ] P7.3 (agent) Unpack into `results/`; run `verify_results`; log any NA with reasons
- [ ] P7.4 (user-remote) Stage 2 for B2 and E with the same token list (placement by the pilot's 1.7x rule); pull checkpoints' metadata and logs
- [ ] P7.5 (user-remote) P-SFT first, then B1, B2 Stage 3 and E Stage 3 on MNLI at 0.6B, one arm per card, two at a time; loss curves of every arm pulled back
- [ ] P7.6 (user-remote) P-SFT at 1.7B (first thing dropped by the budget fallback); PTQ-0 and PTQ-1 at both sizes; B2 and E together at 1.7B only if the sizing rule leaves budget
- [ ] P7.7 (user-remote) Evaluations of every checkpoint (Q2 to Q5) including the final-model general evals (D-15)
- [ ] P7.8 (user-remote) Efficiency measurements (Q6) on one card with the other idle, after the parity gate
- [ ] P7.9 (user-remote) Optional Q7 Stage-2 budget curve, only if the user kept it
- [ ] P7.10 (user-remote) Pull back the exported ternary B2 checkpoint (about 0.4 GB) for the local I2_S conversion, the k1-versus-k3 parity on a trained model and the CPU measurements

## P8 — Analysis

- [ ] P8.5 (user) Choose the minimum-difference rule from the candidates of P6.11 (R-06-16), quoting the choice; the agent records it before running the stats tool on arm differences
- [ ] P8.1 (agent) After P8.5: build `results/master.csv` and `results/local.csv`; headline aggregates; between-arm comparison tables
- [ ] P8.2 (agent) Resolve each SCENARIOS table to a named scenario with evidence; write `reports/Qx.md` in the reporting format
- [ ] P8.3 (agent) Write `reports/summary.md` (experiment × main finding × reader advice), the limitations paragraph and the "Not verified" list
- [ ] P8.4 (user) Decide whether optional experiments stay in the story; log it

## P9 — Figures and tables

- [ ] P9.1 (agent) One task per planned results figure, each in every language (add tasks from `docs/FIGURES.md`)
- [ ] P9.2 (agent) Tables as CSV and Markdown with headers in every language
- [ ] P9.3 (agent) Clipping test over all figures in all languages; fix overflow in the longest language
- [ ] P9.4 (agent) Figures F1, F6, F7, F8, F9, F10 from `results/master.csv` and named data files, each in tr and en
- [ ] P9.5 (agent) Tables T1 to T5 as CSV and Markdown in tr and en; T4 goes to the appendix

## P10 — Release prep

- [ ] P10.1 (agent) Complete README and any translated README; keep the blog URL placeholder
- [ ] P10.2 (agent) Final hygiene scan; verify licences and `data/LICENSES.md`; remove seeded files that stayed unused
- [ ] P10.3 (user) Decide the results policy for release (ship master table and sample vectors? figure generators? trained artifacts?)
- [ ] P10.4 (agent) Build the release tree (allow-list copy, fresh tree, no history)
- [ ] P10.5 (user) Authenticate and push
