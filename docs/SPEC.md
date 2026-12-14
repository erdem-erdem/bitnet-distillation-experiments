# SPEC: Ternarization of an existing LLM: what 1.58-bit does to a 16-bit model

Authority: this file > `docs/IMPLEMENTATION_GUIDE.md` > code comments > everything else.
Changes after gate WG3 / G3 are logged amendments in `progress/DECISIONS.md`, never silent edits.
The paper (BitNet Distillation, arXiv 2510.13998v1) was read in full from its PDF on 2026-12-07; `docs/PAPER_TRACE.md` gives the page of every element and lists what the paper does not state
(those are our choices, open questions O-6 and O-7). Values marked **[paper, verify]** below are verified in that table.

## 1. Purpose
Convert Qwen3-0.6B (full design) and Qwen3-1.7B (limited, see section 4) from 16-bit to ternary (W1.58A8) weights following
the BitNet Distillation method, and measure, against the 16-bit parent, a control that gets the same training without
quantisation, and post-training ternarization: (a) footprint, (b) memory, latency, throughput and energy by kernel path,
(c) MNLI accuracy, (d) held-out perplexity and general benchmarks. One seed, one model family, a reduced Stage 2.
The code is an implementation of the paper's method written by us ("following the paper"), not the paper's released code,
which does not exist in a usable form.

## 2. Locked decisions

| ID | Decision | Reason |
|---|---|---|
| D-01 | Convert an existing pretrained model; no training from scratch | brief L-1 |
| D-02 | The converted model is trained with the three steps of the paper: SubLN insertion, continued pre-training, task fine-tuning with logits and attention-relation distillation; implemented by us from the paper | brief L-2 as amended (DM-6) |
| D-03 | Base models Qwen3-0.6B (full design) and Qwen3-1.7B (parent and PTQ arms; conversion only if budget remains) | DM-5, DM-6 |
| D-04 | Budget: 15 H100-GPU-hours (summed over both cards, O-1 to confirm at the pilot) cover all experimentation and training; trainings and measurements are not cut for budget; Stage-2 tokens are sized at the freeze by the rule and fallback order of section 8 | DM-10, DM-24 |
| D-05 | One seed; the bootstrap covers evaluation-item noise only | brief L-3 |
| D-06 | PTQ arms: calibrated (data disjoint from every eval set) and uncalibrated, minimal variants fixed in section 7.4 | brief L-6, DM-17 |
| D-07 | No hyperparameter search. Values come from the paper and from known-proven settings, each with its source in `docs/PAPER_TRACE.md` or `configs/`; the same rule for all arms; final checkpoint reported; no selection on reported sets | DM-11 |
| D-08 | Stage-2 corpus: FineWeb-Edu (plain FineWeb acceptable), identical token list for B2 and E; deviation from the paper's corpus is listed | DM-7 |
| D-09 | Decontamination: n-gram overlap scan of the exact Stage-2 tokens against every eval set; report rates and removals | DM-13 |
| D-10 | Minimum-difference rule and thresholds are decided after results under `[rigor].thresholds = "after_results"`; a free noise-floor re-evaluation is run first | DM-12 |
| D-11 | Efficiency numbers carry their kernel path (K0 bf16 dense, K1 fake-quant, K2 packed then unpacked, K3 real ternary runtime); parity test before any efficiency run | DM-14, DM-15 |
| D-12 | K3 route: CPU I2_S in the BitNet llama.cpp fork, local PC; GPU ternary kernels not used | DM-21 |
| D-13 | Every code module is reviewed twice before any remote run: exactness to the paper's method, then quality and optimisation; reports saved unedited | DM-23 |
| D-14 | Remote hardware: Linux machine with 2 H100 GPUs, operated by the user. Stage 2 uses data parallelism over both cards only if the pilot shows scaling of at least 1.7x; Stage 3 runs one arm per card, two arms at once, with global batch and data order independent of card count; efficiency timing uses one card with the other idle | DM-23, DM-24 |
| D-15 | Final-model evals: cheap general evals (perplexity, zero-shot suite) on the final task-tuned B2 and E as well as on the Stage-2 checkpoints | DM-16 |

## 3. Arms (conditions compared)

Notation: P = Qwen3 parent, 16-bit. SubLN = extra RMSNorm before the attention output projection (width n_heads*head_dim)
and before the FFN down projection (width intermediate size). Ternary = absmean per-tensor weights in {-1,0,+1} times a scale,
per-token INT8 absmax activations, straight-through estimator, latent 16-bit weights (W1.58A8). Embeddings, LM head, norms and
the KV cache stay 16-bit.

| Arm | Definition | Equals at step 0 | What differs from the arm it is compared with | Confound it isolates |
|---|---|---|---|---|
| P | Parent checkpoint, no training | itself | n/a | reference for general evals |
| P-SFT | P fine-tuned on MNLI with cross-entropy, 16-bit | P | n/a | the paper's FP16-SFT reference and the teacher for Stage 3 |
| B1 | P with ternary linears, no SubLN, no Stage 2, fine-tuned on MNLI with cross-entropy (the paper's BitNet-SFT) | Stage-3 step 0: PTQ-0 applied to P (no head exists in the label-token framing) | versus P-SFT: weights and activations quantised | the cost of naive conversion |
| B2 | BitDistill: SubLN inserted, ternary, Stage 2 (continued pre-training, reduced tokens), Stage 3 (MNLI with cross-entropy + logits distillation + attention-relation distillation from P-SFT) | Stage-2 step 0: P weights ternarised plus SubLN at weight 1; **not equal to P, B1 or E** (SubLN rescales activations, quantisation adds noise) | versus B1: SubLN, Stage 2, distillation together; versus P-SFT: W1.58A8 plus the above | the method under test |
| E | Control: same as B2 with quantisation off (16-bit weights and activations), same SubLN, same Stage-2 token list, same Stage-3 distillation from P-SFT | Stage-2 step 0: P plus SubLN at weight 1. Not equal to P: SubLN divides the attention output (width n_heads*head_dim) and the FFN hidden (intermediate width) by their per-token RMS, which is data dependent and far from identity, so it is not a no-op | versus B2: only the quantisation; versus P-SFT: SubLN, extra tokens, distillation | "more training plus distillation" versus "ternary" (this isolates W1.58A8, not weight ternarization alone) |
| PTQ-0 | Uncalibrated PTQ: per-tensor absmean, round to {-1,0,+1}; per-token INT8 activations; no data | P (or P-SFT) with weights rounded | versus P / P-SFT | the failure of naive ternarization |
| PTQ-1 | Calibrated PTQ, section 7.4: a one-scalar-per-tensor calibration (minimal by design) | P (or P-SFT) with weights rounded, scales chosen on calibration data | versus PTQ-0: calibration | what a one-parameter calibration buys, not what calibration can buy in general |

The PTQ arms carry a parent: `ptq0` and `ptq1` are applied to P (general evals) or to P-SFT (MNLI); the run key says which (section 6).

Checkpoints that are evaluated: P; P-SFT; B1; B2-S2 (after Stage 2, before MNLI); B2 (final); E-S2; E (final); PTQ-0 and PTQ-1
applied to P (general evals) and to P-SFT (MNLI), at both model sizes where section 4 says so.

**Step 0, defined once per arm and stage.** Stage 2 and Stage 3 have different step 0s; each is named by its stage.

| Arm | Stage-2 step 0 | Stage-3 step 0 |
|---|---|---|
| P-SFT | n/a | P itself (label-token framing, no head) |
| B1 | n/a (no Stage 2) | PTQ-0 applied to P |
| B2 | P ternarised, SubLN at weight 1 | the Stage-2 final checkpoint |
| E | P with SubLN at weight 1, quantisation off | the Stage-2 final checkpoint |

Step-0 tests (guide P3.4 and P4.10; they need `ptq/`, so they run after it exists):
1. **B1 versus PTQ-0.** On identical inputs, B1's BitLinear model and an independently implemented PTQ-0 (a separate code path that applies the same reference rule, not the `quant/` functions) produce equal per-layer outputs and equal logits within the stated tolerance; with label tokens the step-0 loss is informative too and is compared (tests/test_ptq.py).
2. **E at Stage-2 step 0 equals P with only two modules added.** With SubLN replaced by identity, E's logits equal P's exactly; this is the property that matters. "E's distillation loss is non-zero" is not a test (true for any student).
3. **B2 and E differ from P** is recorded as a fact about the design (SubLN rescales), not tested as a pass criterion.
4. The Stage-3 teacher is P-SFT in all arms; P-SFT is trained before B1, B2 and E begin Stage 3.

## 4. Experiments

| ID | Question | Arms | Models / units | Data | Metric | Optional |
|---|---|---|---|---|---|---|
| Q0 | Pipeline gate: do the evaluated, packed and runtime paths agree, and is step 0 as specified? | K1 vs K2 vs K3 logits; step-0 tests; quantiser vs reference | Qwen3-0.6B | fixed prompt set | parity JSON, tolerances in SCENARIOS | no |
| Q1 | How big is the converted model, whole and by part? | P, B2 packed at 2 bits and at 1.6 bits (5 trits per byte) | 0.6B and 1.7B | tensor shapes, files | bytes, bits per parameter, ternary-layer ratio, whole-model ratio | no |
| Q2 | How much MNLI accuracy does BitDistill keep? | P-SFT, B1, B2, E | 0.6B | MNLI validation matched and mismatched | accuracy, paired bootstrap | no |
| Q3 | What does conversion do to general ability? | P, B2-S2, E-S2, B2, E (final: perplexity and zero-shot subset) | 0.6B | WikiText-2 test, C4 eval subset, HellaSwag, ARC-Easy, PIQA, WinoGrande, LAMBADA, MMLU | perplexity, accuracy with chance line | no |
| Q4 | How far does PTQ get? | PTQ-0, PTQ-1 on P and on P-SFT | 0.6B | as Q2 and Q3 plus per-layer output error, s_PTQ1/s_PTQ0 per layer and the fraction of weights whose ternary value differs | as Q2 and Q3, log perplexity | no |
| Q5 | What do the 1.7B arms show? | P, P-SFT, PTQ-0, PTQ-1; B2 and E together (B2 alone is not interpretable) only if budget remains | 1.7B | as Q2 to Q4 | as Q2 to Q4 | conversion optional |
| Q6 | What do memory, latency, throughput and energy look like, by kernel path? | P (K0) against B2 (K2; K3 on CPU); at 1.7B the K2 stand-in is PTQ-0(P), labelled as such, because no trained 1.7B B2 is certain | 0.6B, 1.7B | fixed prompts, batch and context grid (section 7.6) | bytes, time to first token, decode and prefill tokens/s, energy/token | E1 and E2 not optional; E3 conditional |
| Q7 | How does the Stage-2 budget change the gap? | B2 with Stage 2 at 0, a fraction, full planned tokens | 0.6B | as Q2 | MNLI accuracy | yes |

The free noise-floor re-evaluation (D-10) is part of Q0: P and one converted checkpoint evaluated twice with different batch
composition; the differences measure harness determinism, which is much smaller than the evaluation-item interval and than any
training-seed spread (unmeasured). It is run on a pilot-quality ternary checkpoint (PTQ-0(P), which exists before the main runs, or a
pilot-run B2); the report says which. Section 7.3 states the floor that does not depend on it.

## 5. Recipe (settings that define a run)

No value in this section may be typed from memory. Each has a source column: `paper p.N`, `library`, or `proven: <named
source>`. Unfilled rows block the stage that needs them; the implementer fills them in P0.9 / P2 and logs how each was read.

| Setting | Value | Source |
|---|---|---|
| Weight quantiser | per-tensor absmean: `s = mean(abs(W))`, `Wq = clip(round(W / s), -1, 1)`, used as `s * Wq` | paper [paper, verify]; cross-check: the BitNet repo converter `weight_quant` |
| Activation quantiser | per-token absmax INT8: `x_q = clip(round(x * 127 / max(abs(x))), -128, 127)` | paper [paper, verify]; cross-check: BitNet CPU `quantize_row_i8_s` |
| Gradient | straight-through estimator through both quantisers, latent 16-bit weights | paper [paper, verify] |
| Converted layers | q, k, v, o projections and gate, up, down projections of every block | paper [paper, verify] |
| Kept 16-bit | embeddings, LM head (tied in 0.6B), RMSNorm weights, SubLN weights, Q/K norm, KV cache | paper [paper, verify]; the activation quantiser acts at the input of every converted linear, including the post-SubLN inputs of `o_proj` and `down_proj` (p.3) |
| SubLN | RMSNorm (eps from the model config) at the input of the attention output projection and of the FFN down projection; weight initialised to 1 | paper [paper, verify] |
| Stage 2 | continued pre-training of the ternary SubLN model, cross-entropy, FineWeb-Edu, tokens T2 per arm | paper [paper, verify]; T2 set at the freeze (section 8) |
| Stage 3 | MNLI: `L = L_CE + lambda * L_logits-KL (temperature tau = 5) + gamma * L_attention-relation` at one layer; lambda = 10, gamma = 1e5 for classification | paper p.5 to 6 (Eq. 13, Algorithm 1). Not stated and fixed by us (O-7): layer 27 (last), `split_heads` 8, relation temperature 1.0, Q/K/V taken as the outputs of `q_proj`, `k_proj`, `v_proj`, a padding mask |
| Sequence length, batch size | 512 and 32 in the paper | paper [paper, verify] |
| Learning rates, epochs, warm-up, schedule, optimiser, weight decay, clipping | paper values where given; otherwise one named, proven setting for Qwen3 fine-tuning, the same for every arm | paper or `proven: <source>`; no search (D-07) |
| Precision | bf16 compute, fp32 master/latent weights and optimiser state | library defaults, logged |
| Seed | one seed, value in `configs/` | D-05 |
| Learning rate per arm class | the paper's per-method values if it gives them (FP16-SFT versus BitNet-SFT may differ); if it gives none, one named proven setting for every arm, and all training-loss curves are logged (SCENARIOS Q2 optimisation clause) | paper or `proven: <source>`; no search (D-07) |
| Stage-2 token list | shard ids, token count and hash, shared by B2 and E | `data/manifest.json` |
| MNLI framing | label tokens, no classification head: prompt `Premise: ...\nHypothesis: ...\nDoes the premise entail the hypothesis? Answer (yes, maybe, no):`, the model predicts one of the single tokens ` yes`, ` maybe`, ` no` (entailment, neutral, contradiction); cross-entropy over the vocabulary at the last prompt token; accuracy by argmax over the three label tokens | the paper does not state it; Eq. 14 is a token-level CE and its evaluation is generation based (p.5 to 6): our choice, O-7 |
| Model pins | Qwen3-0.6B-Base and Qwen3-1.7B-Base at the commits in `configs/models.yaml` (the paper does not say which variant; default base, O-2) | `configs/models.yaml` |

Departures from the paper (tokens, corpus, hardware, selection, sequence length) are listed in the blog's table T2 and in
`progress/DECISIONS.md`.

## 6. Identifiers

Run key: `{model}__{arm}__{stage}__{path}__{eval}__{seed}`, followed by the optional fields of the row type (below).
Every result row, file name and figure input carries it. Allowed values (validated by `scripts/common/ids.py` against the validity matrix):

| Field | Values |
|---|---|
| model | `q3-0p6b`, `q3-1p7b` |
| arm | `p`, `psft`, `b1`, `b2`, `e`, `ptq0-p`, `ptq0-psft`, `ptq1-p`, `ptq1-psft` (the suffix names the parent the PTQ arm is applied to) |
| stage | `base` (p), `s2` (b2, e after Stage 2), `final` (psft, b1, b2, e after Stage 3), `ptq` (ptq arms) |
| path | `k0` bf16 dense, `k1` fake-quant, `k2` packed then unpacked, `k3` ternary runtime |
| eval | `mnli-m`, `mnli-mm`, `wt2`, `c4`, `hellaswag`, `arc-e`, `piqa`, `winogrande`, `lambada`, `mmlu`, `size`, `mem`, `ttft`, `decode`, `prefill`, `energy`, `loadtime`, `sparsity`, `ops`, `kvbytes`, `decon`, `layererr`, `parity`, `noise` |
| seed | `s0` |

Optional fields by row type (a field a row type does not list is rejected):

| Row type | Extra fields |
|---|---|
| accuracy, perplexity, size, sparsity, ops, kvbytes, layererr | none (`layererr` adds `layer=<index>`) |
| Stage-2 budget variants (Q7) | `tok=<Stage-2 tokens in millions>` on `b2` rows, so `b2__s2` at 0, a fraction and the full budget are distinct |
| efficiency cell (`mem`, `ttft`, `decode`, `prefill`, `energy`, `loadtime`) | `bs=<batch>`, `ctx=<context>`, `rep=<repeat>`, `dev=<device>` |
| noise | `rep=<replicate index>` |
| parity | `pair=<k1k2 or k1k3>` |

`configs/validity.yaml` is the validity matrix (which arm exists at which model, stage, path and eval) and a test rejects every
combination outside it; for example `ptq1-psft` has MNLI evals only and `ptq1-p` has general evals only.

Tables. `results/master.csv` holds remote headline rows only (device `h100`); each row has a `device` column. Rows measured on
the local PC (the 8 GB GPU grid and the CPU K3 runs) are reported results too, but live in `results/local.csv` with their device
and path; they never enter `master.csv` (section 7.8). Rows made with a development engine are in neither.

## 7. Evaluation and statistics

### 7.1 Metrics
MNLI accuracy (chance about 33%); perplexity on fixed windows; zero-shot accuracy with chance lines (HellaSwag 25%, ARC-Easy 25%,
PIQA 50%, WinoGrande 50%, MMLU 25%; LAMBADA accuracy and perplexity). The harness is `lm_eval`; task names, prompt formats, metrics
and normalisation variants are frozen in `configs/tasks.yaml` and the harness version is logged. Chance levels are checked
against the task definitions, not recalled.

### 7.2 Paired comparison
Paired bootstrap over evaluation items for accuracy; for perplexity a fixed window set and a paired bootstrap over windows.
B, interval level and seed of the bootstrap are fixed in `configs/stats.yaml` before the first result.

### 7.3 Noise floor, thresholds, what the interval covers
The free re-evaluation measures harness noise. There is no second training seed. Every claimed difference is read against that
noise and against the minimum-difference rule decided after results (D-10, procedure of R-06-16: candidate rules, what each
labels, a recommendation, the user's choice, and the sentence in the report that the rule followed the data). Wording in reports:
"in this run". The interval covers evaluation-item sampling only; training-seed variance and the reduced Stage 2 are not covered.

Two things are fixed now and do not wait for the results:
- **Floor.** Differences smaller than 1 point of accuracy are not ranked, whatever the harness noise measures, because the unmeasured training-seed spread is plausibly larger than the harness noise. The rule chosen after results may be stricter, never looser than this floor.
- **Equivalence margin.** "Equivalent" on MNLI means the interval of the difference lies inside plus or minus 1 point. Three labels with this precedence: *different* (interval excludes 0 and the difference is at least the floor), *equivalent* (interval inside the margin), *inconclusive* (everything else, including a clear difference below the floor). For perplexity the margin is the same relative size in log perplexity (0.01), a proposal the user may change before the freeze.
- **Primary comparisons**, declared now: B2 minus P-SFT and B2 minus E on MNLI-m (MNLI-mm confirms, it does not add), and the whole-model size ratio. Everything else is descriptive, with no ranking.
- **Blinding.** The stats tool refuses to print arm differences until the threshold rule has been recorded in `progress/DECISIONS.md` (P6.11 to P8.1 order). The rule itself is an expected planned amendment to the frozen SCENARIOS and is recorded as one.

### 7.4 PTQ variants (minimal, fixed now)
- **PTQ-0**: per-tensor absmean scale, round to {-1,0,+1}, no data.
- **PTQ-1**: same ternary grid and the same per-token INT8 activations as B2; the per-layer weight scale is chosen to minimise layer
  output error on a calibration set: 128 sequences from a C4 shard disjoint from the eval subset (general case) and MNLI training
  examples disjoint from validation (MNLI case). Shard ids and example ids are recorded. This is a one-scalar-per-tensor calibration, minimal by
  design (it matches the per-tensor scale the runtime needs); the text labels it that way. Because the rounding threshold is tied to the scale,
  PTQ-1 may round most weights as PTQ-0 does, so the report gives, per layer, the ratio s_PTQ1/s_PTQ0 and the fraction of weights whose ternary value differs,
  and the reading rules (SCENARIOS Q4) say that "calibration does not help" means "this calibration cannot help". An optional decoupled rounding threshold
  (TWN-style) with the same per-tensor scale is allowed as part of the same calibration if the user keeps it; it is not run otherwise.
- Graded measures beside accuracy: per-layer output error and log perplexity, because accuracy will sit near chance.
- Consistency check: the step-0 tests of section 3 (B1 against an independent PTQ-0, per layer and on logits).

### 7.5 Footprint (E1, exact)
Bytes by component and whole model from tensor shapes and from files on disk; bits per parameter; ternary-layer ratio and
whole-model ratio; packing at 2 bits per weight and 5 trits per byte (1.6 bits); fraction of weights at -1, 0, +1 per layer;
KV-cache bytes per token; operation counts. The paper's "0.11 GB versus 1.20 GB" basis is checked in the paper and shown beside ours.

### 7.6 Efficiency (E2 and E3)
- **Honesty rule:** every number prints its kernel path (k0 to k3) and which operations the path includes (activation quantisation yes/no).
- **Parity first (D-11):** two tests, rules in SCENARIOS Q0, written before the run. (i) Weight identity: the unpacked K2 weights equal the K1 `s*Wq` bit for bit (exact; no tolerance). (ii) Logits in fp32 compute on a fixed prompt set. K1 and K2 run the same operations on the same device and batch composition, with K2 packed on that device (the scale `mean(|W|)` is a device-dependent reduction: packing on the CPU and evaluating on the GPU changed the last bit of every scale and, through integer-rounding flips, the logits of a collapsed network by KL 0.077 on the 0.6B model), so their logits must be bit-identical; the top-1 and KL tolerance applies only across devices or batch compositions and to K3 (llama.cpp I2_S). The K1-versus-K1 spread (same model, batch 1 against batch 8) is measured too and reported; for a collapsed PTQ network it is large (KL 0.066 measured), which is why the exact test, not a tolerance, gates K1 versus K2. No K2 efficiency number is taken until k1 versus k2 passes; no K3 number until k1 versus k3 passes.
- **Timing protocol.** Same physical card for both timed models; order alternated (ABBA) across repeats; the other card idle, with its process list and idle power recorded; fixed prompt set, fixed generated-token count, the same HF dynamic KV cache for both paths (dynamic, not static: a logged amendment of the earlier text); both paths run the same way (eager for both, or CUDA graphs for both; the choice and the reason are logged, because at batch 1 a 0.6B decode in eager PyTorch is launch-bound and hides kernel differences); warm-up count and synchronisation points fixed in `configs/bench.yaml`; the idle-power baseline is subtracted per cell and reported. K2 keeps only packed weights resident and unpacks one layer at a time, otherwise the resident-memory claim is false.
- **E2 grid (H100, one card; second card idle):** batch 1, 8, 64; context 512, 2048, 8192 where it fits; 3 repeats after warm-up; medians and spread;
  peak and resident memory from the framework counters; time to first token; prefill and decode tokens per second; load time; energy per token from the
  GPU energy counter delta (NVML), GPU board only. Record GPU model, form factor, clocks, power cap, an exclusive-use statement and an idle-power baseline.
- **Local 8 GB GPU:** the same where it fits; rows go to `results/local.csv`.
- **E3 (CPU, local PC):** converted model through the llama.cpp I2_S path: memory, tokens per second, perplexity through the runtime, using the same fixed windows and BOS handling as the HF perplexity. Parent in the same runtime
  in a 16-bit type, plus a Q8_0 parent row as context (not required; an f16 baseline on this CPU, which has no AVX512 or bf16 path, overstates the gain over what people deploy). Not measured if the build or parity fails, with the reason. Until the first trained B2 is pulled back, K3 parity is developed on PTQ-0(P).
- **E4:** quality (MNLI, perplexity) against whole-model bytes for every arm; throughput per joule where both exist.
- K2 time is an upper bound on a ternary runtime; a slowdown under K2 is never written as "ternary is slower".

### 7.7 Decontamination (D-09)
Before Stage 2: n-gram overlap (13-gram, plus containment of eval items in training text) of the exact Stage-2 token set against MNLI
validation, WikiText-2 test, the C4 eval subset, HellaSwag, ARC-Easy, PIQA, WinoGrande, LAMBADA and MMLU. Report rates per set. Filter the Stage-2 text first
(drop documents with a hit; this costs nothing in budget and leaves the eval sets standard); remove eval items only for residual hits, for every arm alike, before any
eval number is read, and take item counts after the scan. The blog states what was filtered and removed. The C4 eval subset and the PTQ calibration subset come from disjoint shards.

### 7.8 Headline path
Headline accuracy and perplexity come from the remote machine's evaluation of the fake-quant path (k1) after k1-versus-k2 parity has passed (k2 is the shipped artifact of the GPU path).
K3 parity gates only the K3 numbers; a failed K3 build blocks no headline number. Efficiency numbers come from their own kernel path.
Rows from the local PC are reported from `results/local.csv` with device and path; development-engine rows never enter `results/master.csv`.

## 8. Budget
Rough until the pilot replaces it; rewritten from measurements at the freeze. Hours are GPU-hours summed over cards (D-14; the user's
sentence "15 hour budget will cover all the experimentation and training" is read that way, to confirm with the pilot's accounting, O-1).

Notation: R2 = Stage-2 tokens per GPU-hour (planning range 100M to 150M from an external report; a FLOPs-based estimate is about 3x higher; neither is measured), T2 = Stage-2 tokens per arm,
N3 = MNLI tokens per run = 392,702 examples x 58 tokens (measured on the validation set with our prompt: mean 58.3, max 248; training mean to be confirmed) x 2 epochs (DM-13; was 3), about 45M. The Stage-3 rate is not the Stage-2 rate (short sequences, teacher forward, fake-quant kernels): the pilot measures it.

| Item | Formula | Estimate (GPU-hours) | Replaced by |
|---|---|---|---|
| Pilot | measured; 8 combinations (two sizes, one and two cards, Stage 2 and 3) | 1.0 | P6.6 |
| Stage 2, B2 and E | 2 x T2 / R2 (T2 = 0.3B) | 4.0 to 6.0 | P6.6 |
| MNLI runs at 0.6B: P-SFT, B1, B2, E | N3 / R2 x (1 + 1 + 1.5 + 1.5) | 2.28 to 3.42 | P6.6 |
| MNLI P-SFT at 1.7B | N3 / (R2 x 0.6/1.7) | 1.29 to 1.94 | P6.6 |
| E2 efficiency grid | defined in 7.6 | 1.0 | P6.6 |
| Evaluations | about 12 arm-evaluations at 0.6B plus 4 to 6 at 1.7B, 0.1 each | 1.6 to 1.8 | P6.6 |
| Final-model general evals | 2 arms | 0.4 | P6.6 |
| PTQ calibration and noise re-evaluations | | 0.4 | P6.6 |
| Subtotal | sum | 11.97 to 15.95 | |
| Reserve | 10% of the subtotal | 1.20 to 1.60 | |
| **Total at T2 = 0.3B** | | **13.2 to 17.5** against 15 | |

**Stage 3 is bound by the number of steps, not by tokens** (review `reviews/all_quality_1.md` QL-05): one run is 12,271 steps per epoch x 2 epochs = 24.5k steps (36.8k at the former 3 epochs) of global batch 32 (about 3 to 7k tokens), and every BitLinear recomputes its quantisers as many small kernels, so a step costs a floor of 0.12 s (plain) to 0.22 s (B2 with teacher and relation loss) on a fast desktop CPU, more on a server CPU. At 3 epochs the four 0.6B MNLI runs would have cost about 4.9 to 8.8 GPU-hours; two epochs scale that by 2/3 to about 3.3 to 5.9 (arithmetic from the reviewer's estimate, not a measurement), against the 2.3 to 3.4 in the table (which prices them by tokens). The table row stays as the token-rate estimate; the pilot's Stage-3 steps per second replaces it, and **if it confirms the step-bound figure the total is about 15 to 18 GPU-hours at T2 = 0.3B (17 to 21 at 3 epochs), which fits only with the fallback order below**. DM-13 already took the epoch cut; a compiled or fused quantiser stays a pilot-measured option, more hours is the user's call (fewer MNLI epochs, a compiled or fused quantiser, or more hours); none is applied without them.

B2 and E at 1.7B are not in the table: they are the surplus order (below). Stage 2 at 1.7B costs about 2.8 times the 0.6B cost per token (parameter ratio); it fits only if the measured throughput is about three times the conservative rate.

Sizing rule fixed in advance: after the pilot, set T2 to the largest value between 0.2B and 0.5B per arm for which the total (every other row, plus a reserve of 10% of the subtotal) is within 15 GPU-hours.
**If even T2 = 0.2B does not fit** (at R2 = 100M the total is about 15.4 hours; the T2 that fits is about 0.18B), apply this order, each step only if the previous one is not enough:
1. drop the 1.7B P-SFT MNLI run (1.7B MNLI cells become NA with that reason; the 1.7B parent and PTQ arms keep their general evals);
2. lower T2 below 0.2B, and state it as the larger deviation from the paper;
3. ask the user for more hours.
Evaluation and efficiency rows are never cut. Cut list otherwise, in order, only with the user's word: Q7; B2 and E at 1.7B; T2 toward 0.2B (the surplus order reversed).
Training placement for the hours: Stage 2 uses both cards only if the pilot's 2-card tokens per second is at least 1.7 times the 1-card rate; otherwise one card runs Stage 2 for B2 and the other for E concurrently. Stage 3 runs one arm per card, two arms at once. The pilot records `nvidia-smi topo -m` and the all-reduce time.

## 9. What the uncertainty statement means
One seed: the bootstrap covers evaluation-item noise only. The noise re-evaluation covers harness determinism, not training randomness.
The report says "in this run" and never "significant" for a single-seed gap. The reduced Stage 2 means B2 is not comparable with the paper's table; the paper's numbers are cross-checks only.

## 10. Rules (all agents)
1. Never invent a number; unmeasurable means `NA` with a reason.
2. Never select anything with the metric you will report.
3. Verify constants against the installed library or the primary source and log how.
4. One source of truth per fact; follow the authority order at the top.
5. Public-repo hygiene: no emails, tokens, absolute user paths or personal names in tracked files.
6. Numerical choices that change results are written into the contract and logged, never left to defaults: rounding mode, divide versus multiply, statistics dtype, epsilon values (read from the reference, with the lines logged).
7. Code reviews (D-13): after a module passes its tests, request the exactness review and the quality review (`docs/REVIEWS.md`); fix or accept each finding with a reason before the module is used on remote hardware.
