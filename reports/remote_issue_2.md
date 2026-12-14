# Remote Issue 2: `train-1p7b-psft` OOM at default `--micro-batch 32` on real MNLI batches

- **Step:** RUNBOOK 6 (`train-psft --model q3-1p7b`)
- **Run key:** `q3-1p7b__psft__final__train`
- **GPU-hours charged:** `0.081 GPU-h` (rc 1)

## Cause & Resolution
- Pilot used synthetic fixed length `58` (`38.7 GB`), whereas real MNLI training batches contain longer prompts (up to ~250+ tokens), pushing `micro_batch=32` on 1.7B to `78.66 / 79.18 GiB` (`torch.OutOfMemoryError` in `stage3.py:123 bwd.backward()`).
- Relaunched with `--micro-batch 16` (gradient accumulation = 2 -> identical global batch 32, identical data order, identical recipe; zero code/config edits).
