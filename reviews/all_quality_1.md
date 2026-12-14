# Review 2 of 2: quality and optimisation (Qwen3 ternary BitDistill code)

(Saved unedited from the reviewer's final message, 2026-12-07. Reviewer: fresh subagent, read-only, ran its own measurements on the local RTX 4060.)

Repo: `outputs/04-scene/repo`. Test run: `python -m pytest` gave **93 passed in 105 s** (CPU only, no skips, no GPU tests). The repo was edited while I reviewed (RUNBOOK 19:01, `inputs.py` 19:04, `measure.py` 18:58). I re-read the changed files and everything below is against the current state. Everything I ran used scratch scripts in `$TEMP` on the local RTX 4060. No repo file was modified.

## Verdict
**BLOCKER 0 / MAJOR 6 / MINOR 11**

| ID | Sev | One line |
|---|---|---|
| QL-01 | MAJOR | `run.py` default `--micro-batch 32` OOMs Stage 2 at 0.6B on 80 GB; the pilot uses 16, so it will not show this |
| QL-02 | MAJOR | `mem` rows are invalid: K0 and K2 are co-resident, so each peak includes the other model |
| QL-03 | MAJOR | No NaN/Inf guard anywhere; a NaN gradient silently destroys the model |
| QL-04 | MAJOR | Checkpoint consumers ignore `.done`; a partial P-SFT or Stage-2 checkpoint is used silently |
| QL-05 | MAJOR | Stage 3 is launch-bound: about 6.4 GPU-h on this CPU versus 2.3 to 3.4 in SPEC section 8 |
| QL-06 | MAJOR | Full-state checkpoint every 500 steps: 73 writes of 7.2 GB per Stage-3 run, not in any budget |

---

## Findings

### QL-01 (MAJOR) Stage 2 micro-batch default OOMs on an 80 GB H100 at 0.6B
- **What:** `scripts/exp/run.py` defaults `--micro-batch` to 32 (`ap.add_argument("--micro-batch", ... default=32)`). RUNBOOK section 6 runs `train-s2 ... --tokens <T2>` without the flag. `pilot.py` defaults to 16, so the pilot passes.
- **Failure:** I measured saved-activation memory on the 4060 with the real 0.6B widths (hidden 1024, inter 3072, 16/8 heads, head_dim 128, ternary + SubLN, fp32 params, bf16 autocast, chunked loss). Layers 2 to 4 at mb=4 give 0.359 GB per layer, about 160 KB/token/layer after removing the bf16 weight-cast copies.

  | Item | GB |
  |---|---|
  | 28 layers, mb=16 (8,192 tokens) | 36.7 |
  | 28 layers, mb=32 (16,384 tokens) | 73.4 |
  | fp32 params + grads + Adam (0.6B) | 9.6 |
  | bf16 weight casts | 0.9 |
  | CE chunk peak (4096 x 151,936 fp32, logits + softmax + grad) | about 9 |
  | **Total at mb=16** | **about 56 (fits)** |
  | **Total at mb=32** | **about 93 (OOM)** |

  E is the same (177 KB vs 175 KB per token per layer). Under 2-card DDP each rank has a per-rank batch of 32, so it is the same OOM.
- **Evidence:** `run.py` line with `--micro-batch`; my measurement script gave 0.359 GB per layer at mb=4. For 1.7B the pilot line uses `--micro-batch 8`: 202.8 KB/token/layer x 28 x 4,096 = 23 GB, plus 32.5 GB static, 3.5 GB casts and 9 GB CE, about 68 GB. That fits, but only barely.
- **Fix:** Default Stage 2 `micro_batch` to 16 (0.6B) or 8 (1.7B), or choose it from model size. Make the runbook pass it explicitly. The pilot must run the exact main-run flags. Add `assert global_batch_per_rank % micro_batch == 0`. Optionally pass `use_cache=False` (see QL-14).

### QL-02 (MAJOR) `mem` efficiency rows include both models' weights
- **What:** `cmd_efficiency` (`measure.py` lines 98-100) keeps `k0` and `k2` on the same GPU for the whole grid. `timing.run_cell` resets the peak, which sets it to the current allocation including the other model. The reported peak is therefore the same offset in both arms.
- **Evidence:** the existing local rows (`results/runs/*__mem__*bs=1__ctx=512*`):

  | Row | Peak | Resident weights |
  |---|---|---|
  | K0 | 1,862,091,264 B | 1,192,100,352 |
  | K2 | 1,872,521,216 B (+10 MB, the transient dense unpack) | 421,397,776 |

  The 0.77 GB real saving is invisible, and K2 looks 0.5% larger than K0. `resident_weight_bytes` (recorded in meta, rep 0) is correct.
- **Fix:** Subtract the other model's resident bytes from each peak (record both numbers). Or load only the arm under test onto the GPU per phase. Do not publish `mem` rows built this way.

### QL-03 (MAJOR) No non-finite guard; NaN passes silently and ends as "done"
- **What:** `clip_grad_norm_` runs with the default `error_if_nonfinite=False`, and nothing tests loss or `gn` for finiteness (`stage2.py`, `stage3.py`).
- **Failure:** I verified on GPU: one NaN gradient gives `gn=nan` and **every** other gradient becomes NaN (`other grad has nan now: True`), so all parameters become NaN at `opt.step()`. The run keeps going, writes `NaN` into `train.jsonl`, saves checkpoints and writes `.done`. The evals then return about 33% and chance-level perplexity with no error. The gamma = 1e5 relation term is the likeliest trigger. In a tiny GPU test its logged `grad_norm` was already 1e4 to 1e5 and the total loss was dominated by `gamma*ad` (about 11k) against CE of about 5.5.
- **Fix:** Use `clip_grad_norm_(..., error_if_nonfinite=True)` and check `torch.isfinite(loss)`. Check at least at every log step, to avoid a per-step sync. Abort without saving a bad checkpoint.

### QL-04 (MAJOR) A checkpoint is consumed without checking `.done`
- **What:** `ckpt.pt` is rewritten every `ckpt_every` steps during training, so it exists from step 500 on. These consumers check only `ck.exists()`:
  - `arms.load_arm` (`arms.py`);
  - the Stage-2 checkpoint load in `cmd_train_s3` (`run.py`), `torch.load(s2)`;
  - the P-SFT teacher load (`run.py`, `load_arm(psft, final)`).
- **Failure:** If Stage 2 dies at step 7,000 of 9,173, `train-s3` still starts from the half-trained model with no error. If P-SFT is partial, a half-trained teacher is used. Evals of a partial checkpoint write valid-looking rows.
- **Related:** the train directory is not keyed by token budget (`train_dir(model, arm, "s2")`). A Q7 run at a smaller `--tokens` into the same directory resumes at `start > last` and silently re-saves the full-budget weights as the fraction run. There is also no config fingerprint in the checkpoint, so resuming with different lr, steps or batch is silent.
- **Fix:** Require `<dir>/.done` (and `step == total_steps`) in `load_arm` and `train-s3`. Put a config hash (`steps`, `lr`, `gb`, `seed`, token sha256) into the checkpoint and refuse a mismatch. Add the token budget to the Q7 directory name.

### QL-05 (MAJOR, budget) Stage 3 is launch-bound and will exceed the SPEC section 8 estimate
- **What:** MNLI batches are about 3 to 7k tokens, and BitLinear recomputes `weight_quant` and `act_quant` as many small fp32 elementwise kernels per layer per step. SPEC section 8 prices Stage 3 by tokens per second. Stage 3 is step-count bound: 12,271 x 3 = 36,813 steps.
- **Evidence:** I timed full fwd + bwd + clip + fused AdamW with 28 layers, tiny widths (so GPU time is negligible), 32 x 60 tokens. This is the floor on a fast desktop CPU (i7-14700K); server CPUs are typically slower.

  | Arm | ms/step | x 36,813 steps |
  |---|---|---|
  | plain / P-SFT | 117 | 1.2 h |
  | E | 127 | 1.3 h |
  | B1 | 163 | 1.7 h |
  | B2 | 174 | 1.8 h |

  B2 and E also run a teacher forward and the QKV hooks and relation loss, so add roughly 25 to 45 ms per step. That is about 6.4 GPU-h for the four arms at this CPU speed, and 8 to 9 h if the server CPU is 1.3 to 1.5x slower. SPEC section 8 budgets 2.28 to 3.42 h for the same four runs. Each BitLinear adds about 0.23 ms per step.
- **Fix (optional, no semantic change):**
  - `torch.compile` (or hand fuse) `weight_quant_parts` and `act_quant_parts`. This cuts about 25 launches per BitLinear to fewer than 6.
  - Or capture the step in CUDA graphs.
  - Add `use_cache=False` to the forward calls.
  - Cache `StepSampler._perm(epoch)` (a 392k to 976k permutation is recomputed every step, about 4 to 10 ms).

  The pilot's Stage-3 steps/s line will show this, so decide at the freeze.

### QL-06 (MAJOR, budget) Full-state checkpoint every 500 steps
- **What:** `ckpt_every=500` writes model + Adam state, about 7.2 GB at 0.6B (24 GB at 1.7B). Stage 3 does this 73 times per run. Each write goes to a `.tmp` first, so peak disk is about 14 GB per run. The pilot sets `ckpt_every=0`, so none of this is in the measured numbers.
- **Failure:** The GPU stalls on every save. At 200 MB/s to 2 GB/s that is 4 to 36 s per save, so 5 to 44 min per Stage-3 arm. Across P-SFT, B1, B2 and E that is 0.3 to 3 GPU-h.
- **Fix:** Use `ckpt_every` of about 3,000 (Stage 3) and 1,500 (Stage 2). Or write the intermediate saves weights-only plus a rare full save, or save asynchronously from a CPU copy. Put it in the runbook with `--ckpt-every`.

### QL-07 (MINOR) Stage-2 token-list sanity check is inert
`cmd_train_s2`: `if steps * gb > tokens.n * 1000` allows 1,000 epochs over the file. A short token file (build stopped early or a heavily filtered corpus) trains for many epochs silently, identically for B2 and E. Also, the docs say a smaller budget "uses its prefix", but the sampler permutes the whole file. Also, a file of exactly T2 tokens wraps a few steps because T2 is counted at 511 tokens per sequence while sequences are 512. Fix: require `steps*gb <= tokens.n`, and check the sha256 against `data/manifest.json`.

### QL-08 (MINOR) Stage-2 gradient accumulation assumes equal micro-batches
`loss / len(micro)` is wrong if `mb` does not divide the per-rank batch, for example gb=64 with mb=24 gives 24, 24, 16 with equal weights. Stage 3 already weights by count. Assert divisibility, or weight by size.

### QL-09 (MINOR) Remote-only crash and race candidates
- `pilot.synth_tokens`: under `torchrun` both ranks do `exists()` then `write` of the same file. A second `wb` truncates the file while the other rank has it memory-mapped (SIGBUS or an empty mmap on the first run). Fix: write on rank 0 only, then barrier.
- RUNBOOK section 5 efficiency `--small` writes rows with device `h100`, so `build_master` puts them in `master.csv`, although the comment says "local table".
- `cmd_size` hardcodes device `"cpu"`, so the size rows (a primary comparison) land in `local.csv`, not `master.csv`.
- Also, the OOM branch of `cmd_efficiency` writes a `ttft` NA row only; the prefill, decode, mem and energy cells are simply absent.

### QL-10 (MINOR) Efficiency harness protocol gaps (`bench/timing.py`, `measure.py`)
- Prefill computes logits for every position (`out = model(input_ids=prompt, use_cache=True)`, no `logits_to_keep`). At bs=64, ctx=2048 that is a 40 GB bf16 tensor, and at bs=8, ctx=8192 it is 20 GB. It dominates peak memory, adds identical lm_head FLOPs to both arms (about 26% of prefill FLOPs), and dilutes the K0/K2 difference. Pass `logits_to_keep=1` for TTFT/prefill, or state it.
- The warm-up uses a 64-token prompt, so first-touch allocator growth and kernel selection for the real (bs, ctx) land in the first measured repeat.
- SPEC 7.6 says "static KV cache", but `bench.yaml` has `cache: dynamic`. It is the same for both arms, but it is a spec/config mismatch to log as an amendment.
- Not recorded for the other card: process list and idle power (SPEC 7.6 requires both).
- In decode K2 the 196 unpack chains (about 10 small kernels each) make bs=1 decode launch-bound (local: K0 35.9 tok/s, K2 12 tok/s). Energy per token for K2 then measures launch overhead, not ternary. SPEC already labels K2 an upper bound, so keep that label.

### QL-11 (MINOR) The accuracy path is not integer arithmetic (bf16 rounding of dequantised activations)
- `act_quant` returns `q/s`, which autocast casts to bf16 before the matmul. On GPU (1024 -> 3072, outliers present) I measured these relative errors against exact integer math (fp64):

  | Path | Relative error |
  |---|---|
  | fp32 K1 | 4.7e-7 |
  | autocast (training and eval path) | 2.8e-3 |
  | pure-bf16 model | 3.7e-2 |
  | int8 codes in bf16, then scale after the matmul | 1.7e-3 |

  In pure bf16 about 0.6% of int8 codes differ from the fp32-input codes.
- Training and headline eval use the same autocast path, so they are consistent. It is not the deployed integer I2_S path (K3), and the K2 efficiency models (bf16 params, bf16 residual) differ numerically from the K1 accuracy path.
- Fix (optional): `F.linear(q.bf16, wq_ternary.bf16)` then multiply by `1/(s_x*s_w)` in fp32. This is exact and cheaper.

### QL-12 (MINOR) Teacher is bf16-rounded P-SFT
`cmd_train_s3` loads the teacher as `load_arm(model, "psft", "final", torch.bfloat16)`, but P-SFT accuracy is evaluated in fp32 params + autocast. The distillation target therefore differs from the evaluated P-SFT (bf16 residual stream across 28 layers). Load fp32 under autocast (1.2 GB more) or state it.

### QL-13 (MINOR) Shipped artifact versus accuracy path
`save_packed` writes the non-ternary remainder (embeddings, norms, SubLN) in bf16, while K1 headline numbers use fp32 latent remainder. The K1-vs-K2 parity runs both in fp32, so the bf16-remainder shipped model is never compared. Also `passes_k1_k2` falls back to `mean_kl <= max(1e-6, 10*spread_kl)` when logits differ. With a collapsed network (spread KL 0.066) that tolerance is 0.66 nats, which is nearly vacuous. The weight-identity gate stays exact, so keep that as the real test.

### QL-14 (MINOR) Training forward builds a KV cache
`model.model(input_ids=...)` in training builds a DynamicCache (verified: `DynamicCache`, 3 layers on the tiny model). It costs about 114 KB/token (about 2.5% of the 4.5 MB/token activations). Pass `use_cache=False` in `Stage2Module`, `answer_logits` and `window_nll`.

### QL-15 (MINOR) Eval-side silent paths
- `run_zeroshot` converts any exception (network error, OOM, a real bug) into an `NA` row that gets `.done`. `verify_results` exits 0 with "missing required: 0" and only prints `NA` lines, so a blip during the PIQA download looks like a finished result. Fix: retry, or make `NA` rows with an `"Error"` prefix fail `verify_results`.
- `expected_n` is `null` for every task, so item counts are never asserted, although SPEC 4.2 says the wrapper asserts them.
- The paired-bootstrap vectors carry no item ids or hashes. Equal length is the only pairing check.
- MNLI and PTQ-1 calibration on padded MNLI batches include pad positions in the error sum.

### QL-16 (MINOR) Log and idle-card handling
- `train.jsonl` is append-only, so steps between the last checkpoint and a crash are logged twice after a resume (the "final-window loss" is unaffected only if the crash is not in the final window).
- Runbook order: P-SFT then B1 run alone on GPU0 and GPU1 idles. B1 (CE only, no teacher) can run on card 1 beside P-SFT. This is about 1 to 2 h of an idle card, which matters if hours are counted as card x wall time (open question O-1).

### QL-17 (MINOR) RUNBOOK and environment details
- Section 1: after `setup_remote.sh` the shell is not in the venv (the script's `source` does not persist). Section 2 `python -m pytest` needs `source .venv/bin/activate` first (stated only in the preface). "About 95 tests" is 93 passed locally.
- `setup_remote.sh` uses `python3 -m venv`, which may need `python3-venv`.
- `env/requirements-remote.txt` versions match what is installed locally (transformers 5.5.4, datasets 4.4.1, lm_eval 0.4.13, accelerate 1.15.0, tokenizers 0.22.2, safetensors 0.7.0). I found no missing package. Not verified: installation from scratch on Linux, and `+cu121` against the `torch==2.5.1` constraint.
- Test gaps: no GPU test; no CUDA bf16 train step in the suite; Stage-3 resume and NaN behaviour untested; the integration test runs with `--ckpt-every 0`; `zeroshot.py` has no test.

---

## Looks sound (leave alone)
- **DDP use:** `no_sync` on non-final micro-batches, with backward outside the context. DDP reads the sync flag at forward, and the gloo 1-process vs 2-process test passes. The tied embedding and `lm_head` are one parameter, so DDP reduces it once. Logging all-reduces only at log steps, with every rank in the collective.
- **Resume:** I ran Stage 3 on GPU in bf16 with a bf16 teacher (fused AdamW, ckpt at step 4, stopped at 6, resumed). The result was bit-identical to the uninterrupted run (max param diff 0.0). The data order is a pure function of `(seed, epoch, step)` and independent of world size. Checkpoint writes are atomic (`os.replace`). `load_state_dict` is strict, and a missing `_extra_state` raises.
- **Optimizer groups:** the 'norm'/'embed'/ndim<2 rule puts the tied embedding and all norms, including SubLN, in no-decay, and the 7 linears per block in decay. Verified: 21 decay tensors for 3 layers, tied head not in decay.
- **Host-device syncs:** none per step. `float(gn)` and `.item()` only at log steps.
- **Quantiser:** weight scale, rounding (half-to-even) and epsilon match the reference rules (exactness is review 1's scope). The STE autograd functions save nothing.
- **K1 = K2:**
  - Weight identity and logits are bit-equal in fp32 on the 4060, including the recorded 4096-position parity run (max abs diff 0.0).
  - The tiny model is bit-equal in fp32 and under bf16 autocast on GPU.
  - Packing on the evaluation device is the right design.
  - My pure-bf16 K1 vs K2 mismatch was my own test construction (bf16-rounded latent), not a defect.
- **Chunked LM loss:** equals full-logits loss in value and gradient (existing test). Its transient CE peak is about 9 GB.
- **Perplexity:** windows, per-window NLL, and the token-weighted mean are correct. The bootstrap is a proper joint resample (10,000 x n int64 is about 1 GB for n about 10k, acceptable).
- **lm_eval wrapper:** I ran it end to end with a tiny model and `limit=16` (arc-e, piqa, hellaswag, winogrande, lambada) and mmlu with `limit=2` (114 items = 57 subtasks x 2). It returned per-item `correct` vectors in a stable order. `HFLM(pretrained=model_object)` runs the fp32 model under the surrounding autocast, matching training. The `dtype` argument is ignored for an object, which is harmless.
- **Decontamination scan speed:** measured 1.1 ms/doc on 1,231-word synthetic documents (0.4 ms for the 13-gram part), so 300k to 500k documents is about 6 to 9 min of CPU. The 12-pass short-item loop is not the bottleneck. The whole Stage-2 build is dominated by tokenisation and streaming (runbook: about 1 h at 0.5B). Short items under 8 words are now excluded and counted (`unscanned_too_short`), which fixes the one-word-heading problem I would otherwise have flagged.
- **`pilot.py` label ids** `[9834, 7196, 902]`: I verified against the tokenizer (` yes`, ` maybe`, ` no`).
- **ABBA helper:** `abba_order(3)` gives A B B A A B, which is balanced. Per-cell peak reset and CUDA-event-style synchronisation (`_sync` before and after) are correct. NVML energy counter use is correct (counter delta, idle subtracted, NA when unavailable).
- **Runbook commands:** I checked them against the code. `python -m scripts.exp.run|measure|pilot|build_inputs|export|verify_results`, `torchrun -m`, `--scan-lm-eval`, `lossmag` and `--allow-proposals` all exist with the stated flags. The old nonexistent scripts are gone. `pull_artifacts.sh` and `make_bundle` look correct.

## Unverified assumptions
- Any H100 timing. All my timings are from an RTX 4060 and a desktop CPU. The Stage-3 floor (QL-05) assumes a server CPU is not faster than this one.
- NCCL 2-card scaling, `nvidia-smi topo`, NVML counter granularity on H100, and fused AdamW resume on H100. Resume was verified on the 4060 only.
- Activation memory extrapolation: linear scaling from 2-layer and 4-layer measurements at mb=4 (0.6B) and mb=2 (1.7B), at seq 512. A real 28-layer run could differ by a few GB. QL-01's 93 GB is an estimate, with a margin of about 13 GB over 80 GB.
- 1.7B Stage-3 and P-SFT memory: not measured directly. The plain-model per-token estimate (88 KB/token/layer measured) gives about 56 GB worst case at mb=32, which fits.
- `lm_eval` full MMLU and HellaSwag runs, with real dataset downloads on the remote host, and the C4 shard and FineWeb-Edu streaming (not cached locally, so the decontamination timing used synthetic documents).
- Whether `pip install` of the pinned set resolves cleanly from scratch on Linux.
- The decontamination hit rate on real FineWeb-Edu text, and how many documents get dropped.
