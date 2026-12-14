# STATUS (dashboard)

Updated by `python scripts/progress.py` (the block below is rewritten; text outside the markers is kept).
Read first in every session, then `progress/TODO.md`.

**Project:** Ternarization of an existing LLM (Qwen3-0.6B/1.7B, BitNet Distillation, one seed, 15 GPU-hours on a 2xH100 Linux machine).
**Gates:** G0 scaffold · G1 local placement · G2 pipeline checks · G3 freeze. See `progress/DECISIONS.md` -> Gate log.
**Open questions for the user:** `progress/DECISIONS.md` -> Open questions.

<!-- AUTO:BEGIN -->
**Overall:** 45/102 tasks done (44%); 4 in progress, 1 blocked, 11 dropped.

| Phase | Title | Done | Doing | Blocked | Todo | Progress |
|---|---|---|---|---|---|---|
| P0 | Scaffold and hygiene | 9 | 0 | 0 | 3 | 75% |
| P1 | Inputs | 5 | 4 | 0 | 3 | 42% |
| P2 | Core method | 5 | 0 | 0 | 2 | 71% |
| P3 | Run machinery and local pilot (gate G1) | 10 | 0 | 1 | 2 | 77% |
| P4 | Export, baselines, evaluation, statistics | 9 | 0 | 0 | 7 | 56% |
| P5 | Remote workflow | 7 | 0 | 0 | 1 | 88% |
| P6 | Remote pilot, baselines and gates G2/G3 | 0 | 0 | 0 | 10 | 0% |
| P7 | Main runs | 0 | 0 | 0 | 9 | 0% |
| P8 | Analysis | 0 | 0 | 0 | 5 | 0% |
| P9 | Figures and tables | 0 | 0 | 0 | 5 | 0% |
| P10 | Release prep | 0 | 0 | 0 | 5 | 0% |

**Current phase:** P0 — Scaffold and hygiene

**Next actions:**
- todo: P0.7 (user) Review SCENARIOS: structure, parity tolerances, the 1-point floor, the equivalence margin, the optimisation-matched margin and the primary comparisons (the minimum-difference rule stays open by design, D-10); the freeze is at G3
- todo: P0.12 (user) Install the Windows build toolchain (cmake, clang/LLVM, Visual Studio Build Tools) for the llama.cpp fork; confirm the CPU supports AVX2 (open question O-5)
- todo: P0.13 (user) Answer O-1 (is the 15-hour budget summed over both cards? read in DM-24 as GPU-hours summed over cards; confirm before the pilot is designed)

**Blocked:**
- P3.14 (user-remote) NCCL 1-card versus 2-card loss agreement on a tiny model within the stated tolerance; record `nvidia-smi topo -m` and all-reduce time (runs at P6.2; reason: the local PC has one GPU)
<!-- AUTO:END -->
