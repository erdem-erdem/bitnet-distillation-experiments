# REVIEWS: code review log (SPEC D-13)

Two reviews per critical module before remote use: **exactness** (against `docs/PAPER_TRACE.md` and the paper) and **quality** (correctness under bf16, determinism, memory and throughput on the target cards, tests, silent failures, efficiency of the harness).
Reports are saved unedited under `reviews/`. Each finding gets a decision: fix, accept (reason), reject (evidence).

| Module | Review | Report file | Reviewer (fresh session or subagent) | Findings (B / M / m) | Decisions recorded | Date |
|---|---|---|---|---|---|---|
| quant, model, pack, train (losses, stage2, stage3, data), ptq, eval/mnli | exactness | `reviews/paper_exactness_1.md` | fresh subagent, read-only | 0 / 3 / 11 | all fixed, DM-9 | 2026-12-07 |
| all code under `scripts/` (quant, model, pack, train, ptq, eval, stats, bench, exp, remote) | quality and optimisation | `reviews/all_quality_1.md` | fresh subagent, read-only (ran its own GPU measurements) | 0 / 6 / 11 | fixed except QL-11, QL-13 and two parts of QL-15 with reasons, DM-11; budget risk DM-12 | 2026-12-07 |
| gguf (`prepare_hf.py`; the fork patches are not written) | both | pending | n/a | n/a | the two reviews are due with P4.13 to P4.15 after the toolchain exists | n/a |
