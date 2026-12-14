# CLAUDE.md: ternary-conversion

**First action in every session:** read `progress/STATUS.md`, then `docs/SPEC.md`, `docs/IMPLEMENTATION_GUIDE.md`,
`docs/SCENARIOS.md`, `progress/DECISIONS.md`. Pick up at the first unchecked task in `progress/TODO.md`.
Authority: `docs/SPEC.md` > `docs/IMPLEMENTATION_GUIDE.md` > code comments > everything else.

## The project in three lines
Question: what happens to Qwen3-0.6B (and, limited, 1.7B) when converted from 16 bit to ternary W1.58A8 weights following the BitNet Distillation method: footprint, memory, latency, energy, MNLI accuracy, general ability, against the parent, an unquantised control and post-training ternarization. One seed, a reduced Stage 2.
Scale: 15 GPU-hours on the remote Linux machine with 2 H100 cards; local development on a Windows PC with an 8 GB GPU. The user runs remote steps and returns artifacts.
This is companion code for a blog post. The critical modules are written by us from the paper and reviewed twice (exactness to the paper, then quality and optimisation; `docs/IMPLEMENTATION_GUIDE.md` section 9).

## Non-negotiable
- Never invent a number: unmeasurable means `NA` with a reason. Never tune toward an expected result. Never select
  anything using the metric you report.
- Scenarios are frozen before the first main run (hash in `progress/DECISIONS.md`); after that, only logged amendments.
- Headline numbers come from the remote machine, through the k1 fake-quant path after k1-versus-k2 parity (packed path) has passed (k3 parity gates only K3 numbers); efficiency numbers come from their own kernel path, always labelled. Remote headline rows are in `results/master.csv`, local-PC rows in `results/local.csv` with device and path; development-engine rows are in neither.
- State what the uncertainty statement means (one seed: the bootstrap covers evaluation-item noise only); never write "robust" or "significant" about a single-seed gap.
- Tokens only through environment variables; never written to a file. Never print or store benchmark text that carries a canary.
- You have no SSH. Remote steps are for the user; give exact commands and wait for the pulled artifacts.
- Ask before: changing a locked decision, anything destructive, anything that spends remote time, anything outward-facing.
  Do not commit or push unless asked. Stay inside this folder; sibling folders are read-only references.
- Public-repo hygiene: no emails, tokens, personal names or absolute user paths in tracked files
  (`python scripts/hygiene_scan.py`). The blog URL stays `<WILL-BE-POPULATED-SOON>` until publication.

## Working loop
1. Take the next task; mark it `[~]` in `progress/TODO.md`.
2. Write the test first for risky code; implement the smallest thing that satisfies SPEC.
3. Verify (tests, a real run on a tiny case), then mark `[x]`. A task is not done until it is verified.
4. `python scripts/progress.py` to refresh `progress/STATUS.md`; add a line with `--log "..."` for anything that deviated,
   surprised you, or that the user should know. Tick and refresh in the same step.
5. Blocked or unsure about a locked item: mark `[!]`, record it under *Open questions* in `progress/DECISIONS.md`, and ask.

## Style
`pathlib`, UTF-8, LF, type hints, short comments that explain why. No speculative abstractions, no dead code, no
fallbacks that hide failures (fail loudly; documented `NA` is the exception). Folder names may contain non-ASCII
characters: never depend on console encoding for paths.
