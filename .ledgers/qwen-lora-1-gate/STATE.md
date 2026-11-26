# Qwen LoRA 1 — Baseline and cosine gate — State

Last updated: 2026-11-25
Last session ended: **2026-11-25, HPClaude (Claude Code on DTU HPC, for Uffe): Q02 setup done on DTU HPC, GPU job queued, not yet running.** See "Q02 run status" below.

## Q02 run status (HPClaude, 2026-11-25 ~15:30 CET)

- **Where:** DTU HPC, user s245109, repo at `~/desktop/nlp-final-project`, big files in `WORK=~/q02_work`
  (no scratch folder exists for this user; home quota 30 GB, ~26 GB used).
- **Setup:** `hpc/go_q02.sh` setup finished: `.venv` built, 1000 photos, Qwen2.5-VL-3B weights, 51/51 tests pass.
- **Fix merged to main:** DTU's `module load python3` sets `PYTHONHOME`/`PYTHONPATH`, which broke `.venv`
  (pip crashed). `hpc/setup.sh` and `hpc/q02.lsf` now `unset PYTHONHOME PYTHONPATH` after the module load.
- **Job:** submitted as a "race" of 3 copies (`q02_race`) to `gpua100`, `gpua40`, `gpul40s` (jobs 30369382,
  30369386, 30369387). The first to start takes a lock (`~/q02_work/q02.lock/winner` names it), cancels the
  others and runs `hpc/q02.lsf` unchanged. Scripts: `~/q02_work/q02_race.lsf`, `~/q02_work/submit_race.sh`
  (outside the repo). `gpuh100` is not available to this user.
- **Check:** `bjobs -J q02_race`; log `hpc/logs/q02_<jobid>.out`, last line `q02 done` (a copy that lost the
  race leaves a short log saying so). `go_q02.sh` does not see `q02_race` jobs: do not run it again while they
  are queued, or Q02 runs twice.
- **Trap still holds:** no other Qwen job until Q02 is done (it rewrites `vlm_qwen25_vl_3b.npz`).
- **Next:** when `q02 done`, Uffe runs `bash hpc/fetch_q02.sh` on the Mac; on "Q02 check passed" an agent
  finishes Q02 (Verification, Notes, ledger rows) per the execution protocol.

Prior (cloud session, 2026-11-25): Q01 done (SPEC Part F written, out-of-scope lines amended).

## Execution protocol (follow exactly)

Read this file → read `.ledgers/qwen-lora/REFERENCE.md` once → read only the current task's file → check
"Blocked by other ledgers" below → do the work, ticking checkboxes → run the task's `## Verification`
command verbatim → fill in the task's `## Notes` → update this file's ledger row, "Current task" pointer
and "Last session ended" line, and the row in `.ledgers/qwen-lora/STATE.md` (umbrella index) → commit as
`Q{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**Q02 — Part V and V+3 on seven languages** (code done; HPC run pending, Uffe). Q01 is done. Q02 is first because Q15, the gate, needs its 7-language behaviour summary (and Kenji's crosslang C11 for the embeddings); the gate is what `.ledgers/qwen-lora-3-training/` Q09 waits for. Trap: Q02 rewrites the shared `vlm_qwen25_vl_3b.npz`; no other ledger's Qwen job may run at the same time.

## Blocked by other ledgers

- **Q15 ← C11 (`.ledgers/crosslang-cosine/`, Kenji)** — the shared Qwen embedding extraction
  (`src/qwen_states.py` + `qwen_states_qwen25_vl_3b.npz`, ADR-QL16). Start Q15 only when C11 is `done` and
  merged to `main`; take the npz from the team drive (check the sha256 in `qwen_states_meta.json`) or
  regenerate it with `.venv/bin/python -m scripts.run_qwen_states`.

This ledger blocks others:
- Q15 → `.ledgers/qwen-lora-3-training/` Q09 (gate verdicts in `vlm_gate.csv` and Q15's Notes).
- Q02 → `.ledgers/qwen-lora-4-eval/` Q10 (Q10 edits the same scripts after Q02).
- Q15 → `.ledgers/qwen-lora-4-eval/` Q16 (same scorer, adapters).
- Q01 should merge before any other ledger's write-up cites SPEC Part F.

## Shared files (do not run in parallel)

`SPEC.md` (Q01) is also edited by `.ledgers/qwen-lora-4-eval/` Q14, vlm-completion V01/V08, word-vectors W01/W10, zeroshot-layers Z02/Z07 — never at the same time. `scripts/run_vlm.py`, `scripts/run_behaviour.py`, `scripts/build_site.py`, `site/` (Q02) are also edited by 4-eval Q10/Q14 and other ledgers' write-ups.

## Open blockers / decisions for the user

See `.ledgers/qwen-lora/STATE.md` (umbrella) — owner blockers are kept in one place.

## Task ledger

Statuses: todo → in_progress → done → (blocked if waiting on user) → retired.
`Depends on`: only tasks whose code or output this one needs; `(1-gate)` etc. names another ledger.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| Q01 | SPEC Part F and the out-of-scope change | | done | — |
| Q02 | Part V and V+3 on seven languages, base baselines | | in_progress | — |
| Q15 | Stage diagnostic on the base model (cosine gate) | | done | Q02, C11 (crosslang-cosine) |

## Critical path

Q02 + crosslang C11 → Q15 → (gate) → 3-training Q09.
