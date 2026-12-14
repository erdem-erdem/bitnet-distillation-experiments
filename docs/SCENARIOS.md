# SCENARIOS: pre-registered reading rules (DRAFT until the freeze gate)

Written **before any main run** so results cannot be read to fit a story. The user reviews this file. At the freeze
gate the agent records its SHA-256 in `progress/DECISIONS.md` and the file becomes read-only. After the freeze any
change is a logged amendment, never an edit. Thresholds below are **proposals**; the user confirms or changes them.

**Threshold mode: left open (`[rigor].thresholds = "after_results"`, DM-12).** This file fixes the structure (questions,
estimands, scenario tables, parity tolerances). The minimum-difference rule and the "breaks" threshold are decided after the
results by the procedure of R-06-16: list the candidate rules, what each would label, a recommendation, the user's choice,
and a report sentence saying the choice followed the data. Because the choice is made after results, it is derived first
from the free noise-floor re-evaluation (Q0), before arm differences are read; the stats tool refuses to print arm differences until the rule is recorded.
Parity tolerances (Q0), the 1-point floor, the equivalence margin and the primary comparisons are fixed now, before runs. The later rule choice is an expected,
planned amendment to this file and is recorded as one in the freeze record.

## Definitions
- **Δ**: the difference in accuracy points (or in log perplexity for perplexity) of one arm minus the reference arm named in
  the scenario, on the same items, with a paired-bootstrap 95% interval.
- **Labels for a difference** (applied in this precedence, one label per comparison):
  1. **different**: the interval excludes 0 and the magnitude is at least the minimum-difference rule (never below the fixed floor of 1 point; candidates for the rule: the larger of the harness noise-floor spread and the bootstrap half-width, or a fixed number of points, chosen after results);
  2. **equivalent**: the whole interval lies inside the equivalence margin (plus or minus 1 point on MNLI; 0.01 in log perplexity, a proposal);
  3. **inconclusive**: everything else, including a clear difference smaller than the floor (it is reported with its magnitude, not ranked).
  "Not distinguishable from 0" is never read as "equivalent". Report the magnitude next to the measured noise floor.
- **Primary comparisons** (declared now): `B2 − P-SFT` and `B2 − E` on MNLI-m, with MNLI-mm as confirmation only, and the whole-model size ratio. Everything else is descriptive with no ranking.
- **Breaks / fails**: open until results (candidates: more than a chosen number of points below the reference; accuracy within the
  chance band of the task).
- **Optimisation matched**: the mean final-window training cross-entropy of B1 and B2 is within 5% (relative, a proposal) of E's, with all loss curves logged. If not, the arm is under-optimised and any accuracy gap is read as "optimisation not matched", not as a cost of ternary.
- **Uncertainty:** one seed. Every conclusion is "in this run"; training-seed variance is unmeasured; the reduced Stage 2 is not the paper's.
- **Kernel path**: k0 bf16 dense, k1 fake-quant, k2 packed then unpacked, k3 ternary runtime. Every efficiency reading names its path.

## Q0: pipeline gate

Naming: the experiments are Q0 to Q7; the post-training arms are PTQ-0 and PTQ-1.

| Check | Pass rule (fixed now) | If it fails |
|---|---|---|
| Quantiser matches reference | `Wq` equals the BitNet converter's `weight_quant` output bit for bit on random and real tensors, with the rounding mode, divide-versus-multiply form, statistics dtype and epsilon read from the reference and logged; activation quantiser equals the CPU `quantize_row_i8_s` rule on random tensors | fix before any run; no stage may start |
| STE | with a detached scale, the gradient through each quantiser equals the identity everywhere (absmax guarantees no clipping for activations; for weights the clip range is stated and tested at the boundary) | fix |
| SubLN placement | exactly the two norms per block at the paper's positions (by module path), widths n_heads*head_dim and intermediate size | fix |
| Step 0 | per SPEC section 3: B1 against an independent PTQ-0 per layer and on logits with identical head weights; E at Stage-2 step 0 equals P exactly when SubLN is identity | redesign the arm; do not run |
| Loss terms | each term equals a naive reference implementation (value and gradient), including temperature 5 and the layer choice; the exactness review (not the agent) breaks the circularity of a reference written from the same reading | fix |
| Tiny overfit | a tiny-model run drives the loss near zero; resume reproduces the curve | fix |
| 1 card versus 2 cards | the gloo-CPU logic is tested locally; the NCCL run is a remote task (P3.14); global batch and data order do not depend on card count | the placement rule of SPEC section 8 is not used until it passes |
| Weight identity k1 vs k2 | unpacked k2 weights equal k1 `s*Wq` bit for bit (exact) | fix; the packed path is not used for efficiency numbers |
| Logit parity k1 vs k2 | same device, same batch composition, fp32 compute, K2 packed on the evaluation device: logits bit-identical (max abs difference 0). Across devices or batch compositions only: top-1 agreement 100% at positions with a top-1 margin above 1e-3 and mean KL at most 1e-6, raised to ten times the measured k1-vs-k1 spread (recorded before the run). Measured on PTQ-0(P) 0.6B on the local GPU, 4096 positions: identical; k1-vs-k1 spread KL 0.066 | same; this gates the headline numbers |
| Logit parity k1 vs k3 (CPU I2_S) | top-1 agreement at least 99% and mean KL at most 1e-2 nats on the fixed prompt set; a failing FFN down-norm patch shows as a large difference | K3 numbers are reported as "not measured" with the reason; no headline number depends on it |
| Decontamination | scan run on the exact Stage-2 token list; Stage-2 documents with hits are dropped first; rates reported per eval set; residual eval-item removals apply to all arms, before any eval number is read | removals listed |
| Noise floor | the harness noise-floor re-evaluation (different batch composition) on a pilot-quality ternary checkpoint and on P; the checkpoint is named in the report | the rule candidates are derived from it, with the 1-point floor |
| Pilot completed | measured Stage-2 tokens per GPU-hour on 1 and 2 cards, Stage-3 steps per second with teacher on one card, all-reduce time, interconnect, one eval pass, one efficiency grid cell | SPEC section 8 rewritten from measurements |

## Q1: footprint (exact)
No inferential scenario; this is arithmetic checked against files.

| Scenario | Evidence | Reading |
|---|---|---|
| S1 count matches disk | shape-based bytes differ from bytes on disk by no more than the stated container overhead | report the numbers |
| S2 count differs | difference above the overhead | find the hidden tensors or tied weights first (guide pitfall 9); do not report until explained |

Also report: whole-model ratio against the 16-bit parent (cannot exceed the ceiling set by the 16-bit embeddings), ternary-layer ratio,
bits per parameter, the fraction of weights at -1, 0, +1, and the paper's size basis beside ours.

## Q2: MNLI accuracy
Let `d_B2 = B2 − P-SFT`, `d_E = E − P-SFT`, `d_B1 = B1 − P-SFT`, and `t = B2 − E` (the ternary effect at equal training) on MNLI-m and MNLI-mm. The primary comparisons are `d_B2` and `t` on MNLI-m; MNLI-mm confirms. First apply the optimisation clause: if B1 or B2 fails the **optimisation matched** test (definitions), the reading is "optimisation not matched" and S1 to S5 below are not claimed for that arm.

Scenarios are read in this order; the first that fits is the reading (labels are those of the definitions).

| Scenario | Evidence | Reading |
|---|---|---|
| S1 conversion equivalent in this run | `d_B2` and `d_E` both labelled *equivalent* | at this budget the converted model matches the 16-bit fine-tuned parent on MNLI within 1 point; not a claim about the paper's budget |
| S2 ternary costs accuracy | `d_B2` labelled *different* and negative, `d_E` labelled *equivalent* | the loss belongs to W1.58A8 (`t` labelled *different* and negative), not to the extra training |
| S3 the training recipe itself changes accuracy | `d_E` labelled *different* (either sign) | extra tokens, SubLN or distillation move accuracy without quantisation; read `d_B2` against `d_E`, not against P-SFT |
| S4 B2 above P-SFT | `d_B2` labelled *different* and positive (S3 does not apply) | check decontamination and the MNLI-like content of Stage-2 text before writing it up; read against `d_E` |
| S5 recipe adds nothing over naive QAT | `B2 − B1` labelled *equivalent* | at this budget SubLN, Stage 2 and distillation did not help; compare with the paper's ablation, which used far more tokens |
| S6 inconclusive | the primary interval is wider than the margin or lies partly inside it and partly outside | report the interval; no ranking |
| S7 none fits | any pattern outside S1 to S6, including MNLI-m and MNLI-mm pointing in different directions | report as unexpected |

## Q3: general ability
Reference: P for B2-S2, B2, E-S2 and E; E-S2 as the reference for the Stage-2 effect (it separates ternarization from extra training). Metrics: perplexity (log scale) and zero-shot accuracies, each with its chance line; MMLU only against its chance line.

| Scenario | Evidence | Reading |
|---|---|---|
| S1 general ability kept | B2-S2 labelled *equivalent* to P and to E-S2 on both perplexities and on at least 5 of the 6 zero-shot tasks (hellaswag, arc-e, piqa, winogrande, lambada, mmlu) | ternarization at this budget costs little on these measures |
| S2 degradation specific to ternary | B2-S2 labelled *different* and worse than P and than E-S2 on at least one perplexity and 3 of the 6 tasks; E-S2 not worse than P on the same measures | W1.58A8 is the cause |
| S3 degradation from the extra training | E-S2 and B2-S2 both labelled *different* and worse than P | not about ternary; Stage-2 data mix (education-filtered text), token budget, or damage from the SubLN re-initialisation that 0.3B tokens did not repair |
| S4 at chance | MMLU or a task within the chance band for a converted arm | report as "at chance in this run"; do not interpret differences inside the band |
| S5 specialisation | final B2 or E worse than their Stage-2 checkpoints on general evals while MNLI is high | task fine-tuning cost general ability; this is the D-15 reading |
| S6 none fits | otherwise | unexpected |

Contamination asymmetry (D-09): P and PTQ arms did not see Stage-2 text; B2-S2 and E-S2 did. Read B2-S2 against E-S2 for the clean comparison; state the asymmetry beside every comparison with P or PTQ.

## Q4: PTQ baselines
Reference: P (general) and P-SFT (MNLI). Contrast `PTQ-1 − PTQ-0` and `B2 − PTQ-1`. PTQ-1 is a one-scalar-per-tensor calibration with little freedom (SPEC 7.4); report per layer the ratio s_PTQ1/s_PTQ0 and the fraction of weights that differ between the two, and read every PTQ-1 result against that.

| Scenario | Evidence | Reading |
|---|---|---|
| S1 PTQ collapses, calibration needed | PTQ-0 at chance or perplexity far above P; PTQ-1 labelled *different* and better than PTQ-0 on the graded measures | the user's expectation held in this run, for a one-parameter calibration |
| S2 both collapse | PTQ-0 and PTQ-1 at chance, graded measures also near equal | a one-scalar-per-tensor calibration did not rescue it at this scale (not a statement about richer calibration); the trained conversion is the only working arm |
| S3 calibrated PTQ is usable | PTQ-1 labelled *equivalent* to B2 on MNLI or perplexity | surprising; check that calibration data is disjoint and the variant matches 7.4 |
| S4 uncalibrated PTQ does not fail | PTQ-0 labelled *equivalent* to P | surprising; check the quantiser, the parity test and the step-0 consistency check |
| S5 none fits | otherwise | unexpected |

## Q5: 1.7B
Same tables as Q2 to Q4 with the arms that ran. B2 at 1.7B is read only together with E at 1.7B. If they did not run, the reading is limited to parent and PTQ arms and the report says so; if the 1.7B P-SFT MNLI run was dropped by the budget fallback (SPEC section 8), the 1.7B MNLI cells are NA with that reason.

## Q6: efficiency, by kernel path
No arm ranking; each reading names its path.

| Scenario | Evidence | Reading |
|---|---|---|
| S1 weight memory as counted | resident weight memory under k2 (packed weights resident, one layer unpacked at a time) equals the E1 count within the container overhead | the footprint claim holds in practice; activations and KV cache are reported separately |
| S2 k2 slower than k0 | decode or prefill time under k2 above k0 | expected for unpack-then-dense; say k2 is an upper bound; no statement about ternary kernels |
| S3 k3 (CPU) gain | memory and tokens per second of the converted model in the I2_S runtime against the 16-bit parent in the same runtime (and a Q8_0 parent row as context) | report with the CPU model, thread count and parity result; no statement about GPUs |
| S4 k3 not measured | build or parity failed | "not measured" with the reason |
| S5 energy | joules per token by path, with the idle baseline subtracted or reported | GPU board only; host and DRAM energy not measured |
| S6 spread larger than the gap | run-to-run spread of repeats (ABBA order, same card) at or above the k0 to k2 difference | the difference is not read |
| S7 none fits | otherwise | unexpected |

## Q7: Stage-2 budget (optional)
| Scenario | Evidence | Reading |
|---|---|---|
| S1 monotone gain | MNLI accuracy rises with Stage-2 tokens by more than the minimum difference between adjacent points | more Stage-2 tokens help in this range |
| S2 flat | no point distinguishable from its neighbours | Stage-2 tokens in this range do not change MNLI accuracy |
| S3 non-monotone or noisy | pattern smaller than the interval | noise, not a finding |

## Reporting format (per experiment)
1. At most four sentences of findings, with numbers.
2. Which scenario occurred, with evidence. If none fits, write "none fits" and report it as unexpected.
3. Unexpected observations. 4. Limitations. 5. One or two sentences for the piece's conclusion, in the text language (Turkish).

## Freeze record
| Item | Value |
|---|---|
| Frozen on | – |
| SHA-256 of this file | – |
| Amendments | none (expected: the minimum-difference rule chosen after results, recorded as a planned amendment) |
