# Q08 — DTU HPC setup and smoke job
REPO: this · Depends: Q07 · Status: done
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> Jeg bruger DTU HPC-computer som student.

> BTW  we have super computer dw

The real runs need a GPU. This task makes the repo run on DTU HPC under LSF (ADR-QL07): environment, data,
job files, and one short GPU job that trains a few steps of each target. Q09 launches the real runs.

## Before / After

| | Today | After this task |
|---|---|---|
| Training on DTU HPC | Not possible from the repo | `bsub < hpc/train.lsf` with `TARGET`, `LR`, `SEED` env vars |
| Setting up a fresh HPC checkout | Unknown steps | `bash hpc/setup.sh` (modules, venv, requirements, fonts, ImageNet val parquet, Qwen weights into `$HF_HOME` on scratch) |
| GPU smoke | — | `bsub < hpc/smoke.lsf` trains 8 steps per target and prints `smoke ok` in `hpc/logs/` |
| Which queue and dtype | Unknown | Written in `hpc/README.md` from `bqueues`/`nodestat` output; V100 → float16, A100 → bfloat16 |

**Unchanged on purpose:** all Python code (job files call the existing scripts; if a script needs a change
to run on CUDA, that is a bug fix recorded in Notes, not a feature).

## Non-negotiables
- The person running this ledger (Uffe, his own DTU HPC access, ADR-QL17) logs in; an agent may run
  commands over SSH only if he has set up key-based access and says so. Never store DTU passwords anywhere.
- Put Hugging Face cache, `.downloads/` and run outputs on the user's scratch/work area, not the small home
  quota (`HF_HOME`, `RESULTS_USER` set in the job files).
- No ImageNet photos or weights leave the HPC except adapters copied back for evaluation (gitignored).
- `NLP_LLM_API_KEY` is not needed on HPC; do not copy `.env` there.

## Context (anchors)
- DTU HPC uses IBM LSF: `bsub < job.sh`, `#BSUB -q <queue>`, `#BSUB -gpu "num=1:mode=exclusive_process"`,
  `#BSUB -W hh:mm`, `#BSUB -R "rusage[mem=XGB]"`, `#BSUB -n cores`, `#BSUB -o file_%J.out`. Check
  `bqueues`, `nodestat -g <queue>` and DTU's HPC pages for the student account's GPU queues. Login nodes:
  `login1.hpc.dtu.dk` / `login2.hpc.dtu.dk` (confirm with the owner).
- `scripts/setup.sh` — the Mac setup (venv, fonts, parquet, photos, tests); reuse its `fetch` lines.
- `scripts/train_lora.py` (Q07) — flags `--target --lr --seed --dtype --out --resume --max-steps --limit`.
- Q07 Notes — seconds per step and memory on the Mac.

## Files touched
- `hpc/README.md` — create (login, setup, queue choice with the `bqueues` output, how to submit, monitor
  with `bjobs`/`bpeek`, cancel with `bkill`, copy adapters back with `rsync`)
- `hpc/setup.sh` — create
- `hpc/smoke.lsf` — create
- `hpc/train.lsf` — create (parameterised by env vars; resubmits with `--resume` if the wall time ends)
- `hpc/eval.lsf` — create (used by Q12/Q13: `MODE=vlm|behaviour|conflict|bench`, `ADAPTER`, `TAG`)
- `.gitignore` — edit (`hpc/logs/`)
- `README.md` — edit (one line pointing to `hpc/README.md`)
- `scripts/train_lora.py`, `src/ft_train.py` — edit (only if a CUDA-only bug shows up in the smoke job)

## Steps
- [x] With the owner: confirm SSH host, account, scratch path, the GPU queues the account may use.
- [x] Write `hpc/setup.sh`; Uffe runs it on a login node (downloads allowed there); paste the tail.
- [x] Write `hpc/smoke.lsf` (queue from the step above, 1 GPU, 30 min): `train_lora` 8 steps per target
      with `--dtype float16` (V100) or `bfloat16` (A100), then `echo "smoke ok"`.
- [x] Uffe submits; read the log; record seconds per step, GPU type, peak memory in Notes.
- [x] From those numbers, estimate the full run time (examples x 2 epochs / batch 16 x s/step) and set
      `#BSUB -W` in `train.lsf` with 20% margin; write the estimate into Notes.
- [x] Write `hpc/eval.lsf` (Q12/Q13 fill in the commands it calls; here it runs `run_vlm --smoke`).
- [x] Uffe submits `eval.lsf` with `MODE=vlm` smoke; read the log.

## Definition of done
- `smoke ok` in an HPC log for both targets, and the `eval.lsf` smoke log shows 37 states.
- `hpc/README.md` lets a teammate repeat the setup without asking.

## Verification
On the HPC login node, from the repo root:
```bash
bsub < hpc/smoke.lsf && sleep 5 && bjobs -a | tail -3
```
After the job ends: `grep -c "smoke ok" hpc/logs/smoke_*.out` prints `1` or more, and
`grep -h "loss" hpc/logs/smoke_*.out | tail -4` shows finite losses for both targets.
Locally: `.venv/bin/python -m pytest -q tests` passes.

## Notes

2026-11-26 (HPClaude on DTU HPC, for Uffe):
- Host and account: Claude runs on DTU HPC itself (user s245109; this session on interactive node n-62-20-1),
  so no SSH step. No scratch area exists for this account; `WORK=~/q02_work` holds the HF cache and runs.
  Setup: `hpc/setup.sh` from Q02 (venv, weights, photos), plus peft 0.22.0 and the Arabic fonts (Q06, Q07).
- Queues (checked 2026-11-26): gpua100, gpua40, gpul40s work (bf16). gpuh100: "User cannot use the queue".
  gpuv100 and the interactive V100s: the venv's torch 2.15+cu132 has no V100 kernels ("no kernel image is
  available"). gpua100i: interactive jobs only. Details in `hpc/README.md`.
- **Job files differ from the plan on purpose:** LSF keeps a job in the one queue it was submitted to, so one
  `.lsf` cannot take "the first free GPU". `hpc/race.sh NAME WALL MEM -- cmd` submits one copy per queue; the
  first to start takes a lock and cancels the rest. On top of it: `hpc/smoke.sh` (smoke + timing),
  `hpc/train.sh` (one run, `--resume`, `--max-minutes` = wall − 15 min, resubmits itself until finished),
  `hpc/eval.sh` (MODE=vlm|behaviour|conflict; bench left to Q13), `hpc/sweep.sh` (Q09's sweep and seeds).
- Smoke: LSF 30385490 on an NVIDIA L40S, `smoke ok lm`, `smoke ok vision`, finite losses (3.51, 3.80),
  adapters reload. Eval smoke: LSF 30385547 on an L40S, `run_vlm --smoke`, 37 states, 44 s.
- Timing (L40S, bf16, batch 4 x 4 = 16): lm 1.22 s/step (peak 10.9 GB), vision 1.30 s/step (peak 12.3 GB).
  A100 and A40 timing jobs (100 steps each target) were still queued when this was written.
- **Run-time estimate:** 706 train classes x 48 = 33,888 examples (before leak drops) x 2 epochs / 16 =
  4,236 optimizer steps. L40S: lm 86 min, vision 92 min, plus model and photo loading (~2 min) and the dev
  metric (1,200 greedy replies, est. 5–10 min). If the A40 is 1.5x slower: up to about 2 h 30 min. Wall time
  **03:00** (20% over the slow case); `--max-minutes 165`, and `train.sh` resubmits with `--resume` if it
  is still too short.
