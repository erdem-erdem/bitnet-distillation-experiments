# RUNBOOK: remote machine (Linux, 2 x H100), operated by the user

The agent cannot reach the machine. Every step lists the exact command, what to expect and what to send back. Run steps in order; a step marked
**GATE** stops the sequence until the agent has read what you sent. All commands run from the repo root with the venv active
(`source .venv/bin/activate`). Stop and paste the last 50 log lines and the run key if anything fails; do not delete outputs.

Budget reminder: 15 GPU-hours summed over both cards. Steps 1 to 3 use no GPU hours beyond seconds; step 5 (pilot) is funded at 1.0 h.
Every shell starts with `cd <repo> && source .venv/bin/activate` (the setup script's activation does not persist; `python3-venv` may have to be installed first).

## 0. The GPU-hour ledger (every GPU command, from step 4 on)
```
python -m scripts.remote.ledger run --label <short-name> --cards <1|2> -- <the command>     # records wall-clock x cards in results/ledger.jsonl
python -m scripts.remote.ledger need <hours>      # before a planned job: exit 1 = does not fit the 15 h, stop and ask
python -m scripts.remote.ledger report            # used, left, per label
```
The ledger charges wall-clock times cards, also for a failed job. Commands below are written without the prefix for readability; with the ledger a
two-card `torchrun` is `ledger run --label pilot-s2-2card --cards 2 -- torchrun ...`. Two jobs on two cards at once are two ledger lines of 1 card.

## 1. Transfer and setup (P6.1)
Locally: `python -m scripts.remote.make_bundle` (runs the hygiene scan first; prints file count, size, sha256).
Copy `bundle.tar.gz` to the machine, then:
```
tar xzf bundle.tar.gz && sha256sum bundle.tar.gz        # must equal the sha256 printed locally
bash scripts/remote/setup_remote.sh                      # venv, torch 2.5.1 cu121, pinned packages, env check, lock file
cat env/check_env.txt
```
Expected: every hard check `[ok]`, two cards named H100, `K1 == K2 on the GPU (tiny model) True`, hub reachable, last line `all hard checks passed`.
Send back: `env/check_env.txt` and `env/remote.lock`. The topology table in it is the interconnect record (`nvidia-smi topo -m`).

## 2. Tests on the target hardware
```
python -m pytest -q 2>&1 | tail -15
```
Expected: no failures (about 100 tests passed locally in about 105 s). The tests were run locally against torch 2.5.1 and transformers 5.5.4, the pins of `env/`.
If a test fails, send the full failure text. Nothing else runs until this is green.

## 3. Inputs: Stage-2 token list and evaluation windows (P1.8, P1.9)
The Stage-2 list (about 0.5B tokens, 2 GB, FineWeb-Edu `sample-10BT`, documents with a 13-gram hit against any evaluation set dropped) is built once
and shared by B2 and E. Building takes about one hour on a CPU (measured 133k tokens/s locally) and no GPU. **Default: build it on the remote machine** (only the 0.14 MB bundle is transferred; nothing from `data/` is copied). Run it in the background so steps 2 and 4 can proceed meanwhile (CPU only, no ledger charge):
```
nohup python -m scripts.exp.build_inputs --model q3-0p6b --stage2-tokens 500000000 --scan-lm-eval > build_inputs.log 2>&1 &
tail -f build_inputs.log     # ends with the manifests; a dropped hub connection means rerun the same command (it restarts, it does not resume)
```
(Building locally and copying `data/` is the fallback only if the machine has no hub access.) The same revision and tokenizer give the same token sha256 on both machines, so the local build, if kept, is a cross-check. Expected: `data/manifest.json` and `data/stage2/stage2_manifest.json` with the token
count, sha256, documents seen and dropped, and per-set `hit` / `unscanned_too_short` counts. Send back both manifests. The agent reports the rates for the blog.
**GATE (inputs):** the agent reads the manifests (hit rates per set, removals) before any evaluation number is read.

## 4. Pipeline gate (P6.2, P6.5, P3.14): pretend-run on the real model
```
python -m scripts.exp.run ptq --model q3-0p6b --arm ptq0-p --allow-proposals
python -m scripts.exp.measure parity --model q3-0p6b --arm ptq0-p --stage ptq
python -m scripts.exp.measure size --model q3-0p6b
python -m scripts.exp.measure lossmag --model q3-0p6b --arm b2 --n 256
torchrun --nproc_per_node=2 -m scripts.exp.pilot --model tiny --what stage2 --steps 10        # 2-card NCCL smoke (task P3.14)
```
Expected: parity JSON `pass: true`, `weight_identity: true`, `max_abs_logit_diff: 0.0`; size ratios `ratio_whole_2bit` about 2.83, `ratio_ternary_layers_2bit` 8.0; the NCCL run finishes and prints `world: 2` and an all-reduce time.
Send back: the printed JSON of parity, size and lossmag, and the output of the last command.
**GATE (G2, pipeline):** parity must be bit-identical; the agent records the outcome against SCENARIOS Q0.

## 5. Throughput pilot (P6.6), funded at 1.0 GPU-hour; there is no tuning step
One card at a time for the single-card numbers, then both cards for the scaling number. Run each line, wait for it to finish:
```
CUDA_VISIBLE_DEVICES=0 python -m scripts.exp.pilot --model q3-0p6b --what stage2 --arm b2 --steps 30 --micro-batch 16
torchrun --nproc_per_node=2 -m scripts.exp.pilot --model q3-0p6b --what stage2 --arm b2 --steps 30 --micro-batch 16
CUDA_VISIBLE_DEVICES=0 python -m scripts.exp.pilot --model q3-0p6b --what stage3 --arm b2 --steps 30 --micro-batch 32 --mnli-len 58
CUDA_VISIBLE_DEVICES=0 python -m scripts.exp.pilot --model q3-1p7b --what stage2 --arm b2 --steps 15 --micro-batch 8
CUDA_VISIBLE_DEVICES=0 python -m scripts.exp.pilot --model q3-1p7b --what stage3 --arm b2 --steps 15 --micro-batch 32 --mnli-len 58
CUDA_VISIBLE_DEVICES=0 python -m scripts.exp.measure efficiency --model q3-0p6b --arm ptq0-p --stage ptq --small
```
Output: `results/pilot/*.json` with tokens per second, steps per second, peak memory and the all-reduce time. Send back all of `results/pilot/`.
The agent then rewrites SPEC section 8 from these numbers, applies the sizing rule and the fallback order, and sets T2.
Stage 2 uses both cards only if the 2-card tokens per second is at least 1.7 times the 1-card rate; otherwise B2 and E run Stage 2 concurrently, one per card.

## 6. Freeze (G3), then the main runs (P7)
After the user approves the freeze (WG3) the agent hands over the exact commands with the final T2 and the confirmed recipe sources (O-6, O-7). The sequence, each resumable (`.done` markers, `--max-steps` is for tests only):
```
# Defaults checked by the quality review: Stage-2 micro-batch 16 (0.6B) or 8 (1.7B), Stage-3 micro-batch 32 (the global batch), checkpoints every
# 1500 (Stage 2) / 3000 (Stage 3) steps (a full-state save is 7 GB at 0.6B); a run that is not finished is never used by a later step.
CUDA_VISIBLE_DEVICES=1 python -m scripts.exp.run train-b1 --model q3-0p6b &          # B1 needs no teacher: it runs on card 1 beside P-SFT
CUDA_VISIBLE_DEVICES=0 python -m scripts.exp.run train-psft --model q3-0p6b ; wait   # teacher; first
python -m scripts.exp.run eval --model q3-0p6b --arm psft --stage final --suite mnli
# Stage 2 for B2 and E (same token file), then Stage 3; B1 and the PTQ arms are independent of Stage 2:
CUDA_VISIBLE_DEVICES=0 python -m scripts.exp.run train-s2 --model q3-0p6b --arm b2 --tokens <T2> &
CUDA_VISIBLE_DEVICES=1 python -m scripts.exp.run train-s2 --model q3-0p6b --arm e  --tokens <T2> &  wait
CUDA_VISIBLE_DEVICES=0 python -m scripts.exp.run train-s3 --model q3-0p6b --arm b2 &
CUDA_VISIBLE_DEVICES=1 python -m scripts.exp.run train-s3 --model q3-0p6b --arm e  &  wait
python -m scripts.exp.run ptq --model q3-0p6b --arm ptq0-p ;  ... ptq1-p, ptq0-psft, ptq1-psft
python -m scripts.exp.run eval --model q3-0p6b --arm <arm> --stage <stage> --suite all      # every checkpoint of SPEC section 3
python -m scripts.exp.measure noise --model q3-0p6b --arm ptq0-p --stage ptq                 # free noise-floor re-evaluation
python -m scripts.exp.measure parity ... ; python -m scripts.exp.measure efficiency ...      # one card, the other idle
python -m scripts.exp.export --model q3-0p6b --arm b2 --stage final                          # the 0.4 GB packed B2
python -m scripts.exp.verify_results
bash scripts/remote/pull_artifacts.sh --with-export
```
(The `<...>` values and the 1.7B lines are filled by the agent at the freeze.) Evaluation runs with the same code for every arm; the first training run and the first eval of each arm are
short checks: send the first 20 lines of `train.jsonl` of Stage 3 (it logs `ce`, `ld`, `ad`, `total`) before the full run continues, so the loss scale of the relation term is seen early.

## 7. Pull results back (P7.2)
```
bash scripts/remote/pull_artifacts.sh [--with-export]       # -> artifacts_<date>.tar.gz, prints size and sha256
```
Includes per-item vectors, run metadata, training logs, parity and pilot JSON, manifests, the lock file and (with the flag) the packed B2. Excludes latent checkpoints,
raw harness logs and every other weight. Copy it to the local machine; the agent unpacks it into `results/` and runs `python -m scripts.exp.verify_results` before any analysis.

## 8. Efficiency measurements (user, remote)
One card per measurement, the other **truly idle** (no process; `nvidia-smi` shows the idle power); both timed models on the same card in ABBA order; run only after the parity gate passed.
```
python -m scripts.exp.measure efficiency --model q3-0p6b --arm b2 --stage final --card 0
python -m scripts.exp.measure efficiency --model q3-1p7b --arm ptq0-p --stage ptq --card 0    # 1.7B stand-in: PTQ-0(P), labelled as such
```
Cells that do not fit are recorded as NA with the reason. K2 time is an upper bound for a ternary runtime.

## 9. Local-only steps
Development, tests, analysis, figure rendering, and the K3 (llama.cpp I2_S) route on the Windows PC: `python -m scripts.gguf.prepare_hf --packed <b2 file> --out build/hf_b2`, then the fork build and conversion
(tasks P4.13 to P4.16, need the Windows toolchain, open question O-5). Rows from the local PC go to `results/local.csv` with their device; they never enter `results/master.csv`.
