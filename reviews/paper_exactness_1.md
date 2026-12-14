# Review 1 of 2: exactness to the paper's method

(Saved unedited from the reviewer's final message, 2026-12-07. Reviewer: fresh subagent, read-only. Scope: quant, model, train (losses, stage2, stage3, data), ptq, pack, eval/mnli, exp against `docs/PAPER_TRACE.md` and the paper text.)

Scope: all 25 rows of docs/PAPER_TRACE.md, SPEC sections 3, 5 and 7, configs/recipe.yaml, and the code and tests you listed. I ran pytest on test_quant, test_losses, test_model, test_train, test_ptq and test_pack, and all passed. I also ran three short checks, shown under the findings they support. Nothing in the repo was modified. Paper quotes carry the PDF page from paper.txt.

## Verdict

BLOCKER 0, MAJOR 3, MINOR 11.

The core formulas are transcribed correctly: Eq. 1 to 3, SubLN placement and widths, the KL directions, Algorithm 1 (checked line by line against p.5), the loss composition, and the cited paper values and pages. The problems are these:
- Three rows claim a test that does not exist.
- One hyper-parameter choice (relation temperature) is presented as settled when the paper's only stated temperature points the other way.
- A deviation in the evaluation protocol is missing from the table.
- Several wordings in the trace overclaim.
- Many silent choices are missing from the table.

## Findings

### EX-01 (MAJOR): rows 10, 11 and 18 cite "recipe load" as their test, and no test checks those values
- What: PAPER_TRACE rows 10, 11 and 18 give "recipe load" as the test.
  - The only recipe-related test is `tests/test_integration.py::test_unsourced_proposals_block_a_real_run` (line ~105). It only checks that a proposal raises `UnsourcedValue`.
  - No test asserts tau == 5.0, lam == 10, gamma == 1e5, global_batch == 32 or max_len == 512.
  - The same gap applies to recipe `alpha`.
- Values: I read recipe.yaml lines 6-9 and 11-12. They match the paper: tau 5.0, lam 10, gamma 1e5, alpha 1.0, batch 32 and length 512 (paper p.6: "We fix the maximum training sequence length to 512 tokens and the batch size to 32", "temperature for logits distillation (Eq. 9) to 5.0", "λ = 10 and γ = 1e5").
- Two recipe entries are not wired into the code:
  - `alpha`: grep finds it only in recipe.yaml. The code has no alpha. It is implicitly 1, which is numerically harmless but misleading, because the key is labelled "sourced, paper p.6".
  - `max_len`: this is never read. 512 is hard-coded as a default at `scripts/exp/inputs.py:42` and again at `scripts/exp/run.py:66`. Editing the recipe would not change training.
- Failure scenario: someone edits `tau` or `max_len` and the typo goes unnoticed. For `max_len` the edit is also silently ignored. Rows 10, 11 and 18 stay "verified".
- Fix:
  - Add a test that loads `configs/recipe.yaml` and asserts the paper-sourced values (tau, lam, gamma, alpha, global_batch, max_len) and that their source strings start with "paper p.6".
  - Pass `max_len` from the recipe into `mnli_examples`.
  - Either implement `alpha` as a multiplier in `attention_relation_loss` or delete the key.

### EX-02 (MAJOR): the Algorithm 1 `temperature` choice (1.0) is justified by an unverified claim, and the obvious alternative (tau = 5) is not listed
- What: row 14 and recipe.yaml line 12 say `temperature` is "undefined" and pick 1.0, "consistent with gamma = 1e5". The paper's only stated temperature is "we set the temperature for logits distillation (Eq. 9) to 5.0" (p.6). That is scoped to logits distillation. Algorithm 1 uses an unqualified `temperature` (p.5). Setting it to the same tau = 5 is a natural reading and is not mentioned as an alternative.
- Evidence (illustrative, random Gaussian states, B=4, L=256, d=128, split 8): `attention_relation_loss` gives 0.0192 at T=1 and 0.00077 at T=5. Times gamma = 1e5, that is about 1900 versus about 77, against a CE of about 1.
  - Real states are more correlated, so the true values differ. The point is that the loss balance depends strongly on this one unstated number.
  - The statement "consistent with gamma = 1e5" is not demonstrated anywhere.
- Related: row 13 calls Algorithm 1 "the released-style code". The trace header says no training code was found. "Released-style" is unsupported wording. The paper only has pseudo-code, and the file names "Pseudo Torch Style Implement".
- Failure scenario: gamma * L_AD dominates the total loss at T=1, because nothing in the repo bounds it. Grad clip 1.0 then makes CE and KD almost irrelevant. Or, if the authors used T=5, we are about 25 times off in AD weight and the blog cannot tell the reader.
- Fix:
  - List "temperature = tau = 5.0" as the alternative in row 14.
  - Log gamma*AD, lam*LD and CE separately at step 0 (stage3 already logs `ld`, `ad` and `ce`) and quote them in the report.
  - Delete or soften "consistent with gamma = 1e5" and "released-style code".
  - Decide at the freeze with the logged magnitudes, not with the argument.

### EX-03 (MAJOR): the evaluation protocol differs from the paper and is not in the deviations list
- What: the paper evaluates with generation: "we fix the sampling parameters by setting top-p to 1.0 and the temperature to 0. Classification performance is evaluated using accuracy" (p.6).
  - `scripts/eval/mnli.py:38-40` takes the argmax over only the three label-token logits at the last prompt position. It never generates, and it cannot produce an invalid answer.
  - Row 22 mentions the generation-based evaluation only to justify the training framing.
  - The closing deviations list (PAPER_TRACE line 36-37) names "MNLI framing (label tokens)" but not the restricted-argmax scoring.
- Also, the CE is over the full vocabulary at one position. Eq. 14 sums over |y_i| tokens. For a one-token label the sum equals one term, but "token-level over the target tokens" (row 9) is not what the code does.
- Failure scenario: a weak ternary arm, such as B1 or PTQ-0, that would emit non-label text under greedy generation is scored as a three-way classifier. Its accuracy is inflated against the paper's Table 1 numbers (row 23). The blog then compares like with unlike.
- Fix:
  - Add a row for "evaluation: restricted three-way argmax at the answer position versus greedy generation".
  - Add it to the deviations list.
  - Optionally report the unrestricted-argmax accuracy as well. The full-vocabulary logits are already computed in `answer_logits`.

### EX-04 (MINOR): row 21's "agree except below 1e-5" is wrong, and "bit-exact" holds only for fp32 activations
- Row 21 says the +eps (paper) and clamp (reference) forms "agree except below 1e-5". They do not agree elsewhere. Using eps = 1e-5, which the paper does not specify, the rounded values differ for 0.0105 % of activation elements and 0.063 % of weight elements on random data. These are small but non-zero. The paper's text also gives no numeric eps, which row 21 does not say.
- Test claim: `test_quant.py::test_act_quant_bit_exact` runs fp32 only. I ran the repo's `act_quant(...).to(bf16)` against the reference `quant_input` executed on a bf16 tensor, as the reference does. 44.5 % of elements differ. The reference computes `s` in the input dtype; the repo computes statistics in fp32 (`ternary.py:52-56`). The docstring lists "statistics and rounding in fp32" as a choice, but the rows 4, 5 and 21 say "bit-exact against the reference rule" with no dtype qualifier. `test_weight_quant_bit_exact` does cover bf16 and fp16, but only because the reference casts to float for weights.
- Failure scenario: the K1 bf16-autocast training and evaluation path is not what the reference does, and the table says it is.
- Fix: reword rows 4, 5 and 21 as "fp32-statistics variant of the reference; bit-exact to it for fp32 inputs (activations) and all dtypes (weights)". State that the paper's eps value is not given. Add a bf16 activation test that pins the intended behaviour. It will not match the reference, so document it as a deliberate difference.

### EX-05 (MINOR): rows 2 and 3 have a weak test, and the activation-quantiser placement is not in the table
- `test_subln_only_adds_two_norms_per_block_and_identity_matches` checks the count, the widths, weight 1, and that disabling the norm restores the logits. Nothing shows the norm sits at the input of `o_proj` and `down_proj` and not after them. A hook on `proj` asserting an RMS-normalised input would show it. In the code, `SubLNLinear.forward` (`convert.py:164-165`) is correct, so no bug, but the test would pass with the norm moved to the output.
- Placement and widths match the paper (p.3, Eq. 4 and 5: "right before the output projection ... before the output projection of the FFN"): n_heads*head_dim = 2048 and intermediate 3072 for 0.6B.
- Silent: the activation quantiser is applied at the input of every converted linear, including the post-SubLN input of `o_proj` and `down_proj`. The paper's wording ("hidden representations entering quantized projection layers are variance-stabilized", p.3) supports it, but row 7 does not state it. Row 7's test checks only the counts (21 BitLinear in the tiny model) and that the head is untouched. It does not check the q/k norms, RMSNorms or SubLN stay 16-bit.
- Fix: add a hook-based placement test and a test that all non-linear parameters keep their dtype.

### EX-06 (MINOR): row 9's test proves arithmetic only
- `test_losses.py::test_total_loss_composition` tests `total_loss`, a three-line function. Nothing tests that `stage3_losses` (`stage3.py:62-77`) feeds the right operands: CE over the label token only, `logits_kd_loss` with `cfg["tau"]`, `ad` with `cfg["relation_layer"]` hooks and `cfg["split_heads"]`, `cfg["relation_temperature"]`, and the final `lam`, `gamma` weighting.
- `test_distillation_loss_zero_when_student_equals_teacher` calls it with `S3_CFG`, but with a zero loss no weighting is visible.
- Failure scenario: swapping `lam` and `gamma` in the call at `stage3.py:76` would pass every test.
- Fix: one test with a non-trivial student and teacher asserting `out["total"] == ce + lam*ld + gamma*ad` using the dict's own parts, with distinct lam and gamma values.

### EX-07 (MINOR): Stage 2 silent choices and row 8's test
- Eq. 7 is `-(1/N) Σ_i Σ_t log P`: a sum over tokens, a mean over sequences (p.4). The code is a per-token mean (`stage2.py:289-294`), a factor of about 511 smaller. With Adam this mostly cancels, but grad clip 1.0 and eps make the scale matter. The trace says "next-token CE (Eq. 7), verified" without noting it.
- Also silent and not in the table:
  - Documents are concatenated with EOS into fixed 512-token chunks (`inputs.py:150`, `data.py:243`).
  - There is no document attention mask, so attention crosses document boundaries.
  - There is no BOS.
  - Stage 2 is run with quantisation on. The paper says "finetuning the modeling-modified pre-trained LLMs attained from § 3.1" (p.4) and does not say explicitly that the ternary quantisers are active. Fig. 2's caption implies it. A reading note is warranted.
- Test: `test_stage2_trains_and_resume_reproduces` shows the loss decreases and resume reproduces. It does not test the next-token shift (`h[:, :-1]` against `ids[:, 1:]`, `stage2.py:305-306`). The shift is correct on reading, but a test where the shift is wrong would still decrease the loss on the periodic synthetic token stream.
- Fix: add the Eq. 7 reduction and the packing choices to the table. Add a test with a deterministic sequence verifying the shift, for example a target equal to the previous token plus 1.

### EX-08 (MINOR): rows 14 and 15 do not cite the Algorithm 1 shape comment; the test is shape-only
- Algorithm 1 comments (p.5) say the states are `[3, B, num_heads, seq_len, head_dim]`, a single stacked tensor with one head count for Q, K and V. Row 15 says "GQA not discussed" and keeps the K and V at 8 heads. The comment is evidence the authors had equal head counts (probably after repeating K and V).
- I checked that the choice is benign: with `repeat_interleave` to 16 heads and `split_heads` 8 or 4, the loss is identical to 7 digits (0.0532372 against 0.0532372 and 0.0267283 against 0.0267283, random states). So the choice does not change the value for the configured `split_heads` = 8. State this in row 15 and cite the comment.
- `test_qkv_capture_shapes_gqa` checks shapes only. It does not check that the values are the `q_proj`, `k_proj` or `v_proj` outputs (pre q/k norm and pre-RoPE), which is the actual choice. A forward-hook equality test would do.

### EX-09 (MINOR): row 16, the padding mask and micro-batching
- Row 16 says the masked loss "equals Algorithm 1 when all ones". True, and tested. In training, the mask is always passed (`stage3.py:74-75`), and with padded batches the value is not Algorithm 1's. This is declared, but it means the training objective is never the paper's literal one.
- Not in the table: the masked branch normalises by the number of real rows in the micro-batch (`losses.py:313`), and gradient accumulation weights micro-batches by `len(m)/len(idx)` (`stage3.py:114`). If `micro_batch` < `global_batch`, the loss differs from the global-batch mean. With the default micro-batch 32 equal to the global batch 32, there is no effect.
- Fix: say so in row 16, and weight accumulation by real-row count or require `micro_batch == global_batch` for the headline run.

### EX-10 (MINOR): batch size 32 is global or per device, and the paper is silent
- The paper trains on "8×AMD Mi300X" and says "the batch size to 32" (p.6). It does not say whether this is global or per device. The code uses global 32 (`recipe.yaml`, `StepSampler`). A per-device reading would give 256 globally and 8 times fewer steps per epoch. Row 18 says "verified".
- Fix: mark row 18's batch as "global versus per device not stated; we take global" and add it to open question O-7.

### EX-11 (MINOR): precision choices not in the table
- The paper says "FP16" for the teacher and the baseline. The code uses bf16 autocast for training and evaluation, with the teacher weights stored as bf16 (`run.py:88`, `load_arm(..., torch.bfloat16)`). The relation loss upcasts Q, K, V to fp32 (`losses.py:299-300`), while Algorithm 1 runs in the model dtype. The KD logits are cast to fp32. SPEC section 5 mentions bf16 compute and fp32 masters, but PAPER_TRACE does not list any of it.
- Fix: one row "numeric precision: bf16 autocast, fp32 master weights, fp32 loss terms; the paper says FP16".

### EX-12 (MINOR): data handling choices missing from the table
- Silent choices in `data.py`:
  - Over-long prompts keep the last 512 tokens (`data.py:187-189`). The head of the premise is dropped.
  - The last partial batch of each epoch is dropped (`data.py:213`).
  - Training uses the full MNLI train split, with no held-out split (the choice of epoch count is also unspecified, which row 19 covers).
  - The label-word order (" yes", " maybe", " no" for ids 0, 1, 2) is sound for GLUE but only checked with a fake tokenizer in `test_label_tokens_and_collate`. `label_token_ids` raises at run time if a word is not a single token, which is good, but there is no recorded check with the real Qwen3 tokenizer in the tests.
- Fix: add one row listing these and note the real-tokenizer check as a remote-run task.

### EX-13 (MINOR): no row for the PTQ arms, the packing format or the `mult` scalar
- PTQ-0 and PTQ-1 (`ptq.py`) and the 2-bit and 5-trit packers are not paper methods. The trace has no row saying so. PTQ-0 uses the same quantiser (checked: `ptq0` calls `convert_qwen3`). PTQ-1 (a 25-point geometric grid from 0.5 to 2.0 on `mean|W|`, MSE objective) is entirely ours. The paper's Table 4 "BitDistill-G / -A" (GPTQ and AWQ) are different things. A reader could cite the PTQ arms as "the paper's baseline".
- Naming: SPEC 7.4 and the report text use `s_PTQ1/s_PTQ0` as the ratio of dequantisation scales (= `mult`), while in `ternary.py` the variable `s` is the reciprocal (1/(mean*mult)). The ratio of the code's `s` is 1/mult. The report field is `mult`, so it is consistent, but the name invites an inverted reading.
- Row 24's basis for 0.11 GB: `save_packed` casts all non-ternary floating tensors to bf16 (`size.py`, in `save_packed`), whereas K1 evaluation holds them in fp32. Parity tests convert in memory, so this rounding is not covered by the K1 versus K2 parity.
- Fix: add a row "PTQ-0/1 and packing: our addition, not in the paper" and rename or document the `s` convention.

### EX-14 (MINOR): SPEC section 3 is stale against the label-token framing
- SPEC section 3 says B1's step 0 is "PTQ-0 applied to P plus a newly initialised MNLI head", P-SFT "plus a newly initialised MNLI head", and the step-0 test mentions "identical head weights". SPEC section 5 and the code use label tokens, no head. No head exists. The "Kept 16-bit" row still says "MNLI head if any".
- Fix: update section 3 and its step-0 table to the head-less framing.

## Rows verified without issue

For each, I checked the paper text, the code and the test. None have findings beyond those above.
- Row 1: three stages (p.3).
- Rows 2 and 3, formula and widths: Eq. 4 and 5, SubLN width 2048 and 3072 for Qwen3-0.6B, RMSNorm weight 1, eps from the config. The placement test is weak (EX-05), and the not-stated status is right.
- Row 4: Eq. 1 and 2 transcribed correctly, per-tensor absmean, nearest rounding (`torch.round`, half to even), RoundClip, detached scale. Weight bit-exactness to the reference holds in fp32, bf16 and fp16.
- Row 5: Eq. 3 is absmax and per-token over the last dimension. The paper's "absmax and absmean" text mismatch (p.3) is correctly noted. The clip range -128 to 127 is correct, and with absmax scaling it never clips.
- Row 6: STE is the identity for both quantisers, the scale is detached, and the latent fp32 parameter is shared (`from_linear` reuses the Parameter).
- Row 12: KL direction is KL(teacher ‖ student) (`F.kl_div(log s, t)`), temperature applied to both, batchmean, no tau^2. `test_kd_value_and_grad_match_naive` compares against an explicit-loop formula that would fail on the reverse direction.
- Row 13: Algorithm 1 transcription matches p.5 line by line: regroup via `transpose(1,2).reshape(B,L,split,D).transpose(1,2)` with `D = heads*d // split_heads`, `F.normalize`, matmul, `/ temperature`, reshape to rows, softmax, `clamp(1e-8)`, `kl_div(log(s_prob), t_prob, batchmean)`, summed over Q, K, V. Value and gradient tests pass. Eq. 12 versus Algorithm 1 discrepancy (no normalisation and a sqrt(d_r) divisor in Eq. 12) is correctly identified. The single-layer reading follows p.4.
- Row 17: the teacher is frozen and in eval mode with no gradient (`stage3.py:89-91`, `test_stage3_distillation_runs_all_terms_and_teacher_frozen` checks the state is unchanged).
- Row 16: the mask test checks all-true equality and that pad content is ignored.
- Rows 19, 20, 22 (framing part), 23, 24 and 25: statuses are right. The values and pages of row 23 match the paper text: Table 1 MNLI 0.6B 88.01 / 74.09 / 88.17; Table 5 (74.09, 76.30, 86.73, 88.04, 88.17); Table 6 (86.73, 87.32, 87.67, 88.17). The 0.13 point arithmetic is right (88.17 − 88.04). Row 24's 427 and 1,135 tokens/s, 1.20 and 0.11 GB are correct.
- Page numbers: all pages in the trace match the paper text (p.2 for Eq. 1 and 2, p.3 for Eq. 3 and 4 and 5, p.4 for Eq. 7 to 12 and Fig. 3b, p.5 for Algorithm 1 and Eq. 13 and 14, p.6 for tau, lambda, gamma, 512, 32, 8 x MI300X, 10B FALCON tokens and Table 1, p.9 for Tables 5 and 6). Row 17's "p.9" for Fig. 3c cites the text, while the figure sits on p.8, which is fine.

## Unverified assumptions

1. The paper's eps value, SubLN norm type, layer index, `split_heads`, `temperature`, the batch-size scope, learning rate, schedule and epochs. All are open and listed, except the ones in EX-02, EX-10 and EX-11.
2. Which Qwen3 variant (base or post-trained) the paper used. The repo defaults to base (O-2).
3. Whether the paper's Q, K and V states are taken before or after the q/k RMSNorm and RoPE, and whether K and V are repeated. Eq. 6 implies pre-norm, pre-RoPE. The repeat is benign at `split_heads` = 8 (EX-08).
4. Whether the paper's KD is computed at one position or at every response token. The label-token framing makes one position the only option, and it is untestable against the paper.
5. That Stage 2 runs with the ternary quantisers on (EX-07).
6. That a restricted-argmax accuracy is comparable to the paper's generation accuracy (EX-03).
7. Real-tokenizer behaviour (single-token label words, truncation counts) and the magnitude of each Stage-3 loss term on real data; both need the remote machine.
8. Real-model behaviour of bf16 K1 versus the real int8 and ternary kernels. This depends on the K3 parity, which is out of this review's scope.

Files read: `docs/PAPER_TRACE.md`, `docs/SPEC.md`, `configs/recipe.yaml`, `configs/models.yaml`, `scripts/quant/ternary.py`, `scripts/model/convert.py`, `scripts/train/{losses,stage2,stage3,data,loop}.py`, `scripts/ptq/{ptq,independent_ptq0}.py`, `scripts/pack/*.py`, `scripts/exp/{run,arms,inputs}.py`, `scripts/eval/mnli.py`, `tests/{test_quant,test_losses,test_model,test_train,test_ptq,test_pack,test_integration}.py`, and the reference repo's `weight_quant` and `quant_input` (`gpu/model.py` lines 69-71, 79-81).
