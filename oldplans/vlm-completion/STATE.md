# Part V completion — State

Last updated: 2026-11-25
Last session ended: **Retired 2026-11-26 (ADR-VC11): Qwen is out of scope; no task had started.**
Prior: **Ledger written, no task started.** A planning agent read `SPEC.md` Part V, the
polysemy mini-test and V+, the Part V code (`src/vlm.py`, `scripts/run_vlm.py`, `run_behaviour.py`,
`run_conflict.py`, `src/compare.py`, `src/config.py`, `src/concepts.py`, `src/embed.py`,
`scripts/run_core.py`, `tests/test_vlm.py`) and `FINDINGS.md` sections 7 to 10, and wrote ADR-VC01 to
ADR-VC10. Eight of them fill gaps SPEC leaves and are marked **proposed, confirm with owner**. Starting
point: `main` at `e30ecd4`, `.venv/bin/python -m pytest -q tests` → `51 passed`. Findings that shaped the
plan: the paper's vocabulary is not in the repo (it is `lexicon/vocabulary.tsv` in the paper's GitHub
repo, MIT); of SPEC's six polysemy words only crane has two ImageNet classes (134, 517); SPEC's V+2 asks
for "B's name" but Part V's template asks nothing and its photo route is a 20-photo mean.

## Execution protocol (follow exactly)

Read this file → read `REFERENCE.md` once → read only the current task's file → do the work, ticking
checkboxes → run the task's `## Verification` command verbatim → fill in the task's `## Notes` → update
this file's ledger row, "Current task" pointer, and "Last session ended" line → commit as
`V{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**V01 — SPEC: fix the open method details** (this repo).
First because V04, V06 and V07 may not run before their method is in `SPEC.md`. It depends on no code,
but it is **blocked on the owner** confirming the proposed ADRs (see "Open blockers"). The trap: do not
write a proposed ADR into SPEC as if it were decided; write only confirmed ones and stop on the rest.
V02, V03 and V05 do not need V01 and can run first or in parallel (V02 also waits on ADR-VC02).

## Environment

- Mac: `.venv/` exists with torch, transformers 5.23; `bash scripts/setup.sh` recreates it. Qwen weights,
  DINOv3-H and CLIP are in the Hugging Face cache. ImageNet val parquet in `.downloads/imagenet_val/data/`.
- Caches needed by V07: `results/<user>/embeddings/core_dinov3_h.npz`, `core_clip_b16.npz`,
  `vlm_qwen25_vl_3b.npz` (owner's Mac only; otherwise run `run_core`, then `run_vlm`).
- Network: V02 downloads one file from `raw.githubusercontent.com`.
- Long jobs (V06 about 1.5 h) run in the background (`run_in_background`); wait for the notification.

## Open blockers / decisions for the user

- **Confirm or change the proposed ADRs** in `DECISIONS.md`: ADR-VC02 (500 words: paper's
  `vocabulary.tsv`, no brands, no pseudowords, uniform draw), ADR-VC04 (separate `vlm_agreement.csv`),
  ADR-VC05 (V+2 uses the V+1 pairs and photo and the V+3 questions), ADR-VC06 (V+2 margin, n, flip
  definition), ADR-VC07 (V+2 "third concept" baseline), ADR-VC08 (polysemy words crane, tank, pitcher;
  mouse, bat, nail dropped), ADR-VC09 (polysemy candidates and centering, VLM at layer 36). Unblocks V01
  (all), V02 (VC02), and through V01 the runs V04, V06, V07.
- **Cross-ledger scheduling** (no owner action unless both ledgers run at once): V01 must not run in
  parallel with qwen-lora Q01 or Q14 (`SPEC.md`); V08 must not run in parallel with Q02, Q04, Q08 or Q14
  (`FINDINGS.md`, `HANDOVER.md`, `README.md`, `scripts/build_site.py`, `site/`); V07 must not run while
  Q02's `run_vlm` rewrites `vlm_qwen25_vl_3b.npz`. Sibling ledgers written the same day add more SPEC and site editors: word-vectors W01 and
  zeroshot-layers Z02, Z07 (`SPEC.md`); zeroshot-layers Z03, Z09 (`FINDINGS.md`, `build_site.py`, `site/`). FINDINGS section numbers: whichever of V08 and Q14
  lands second takes the next free numbers.

## Task ledger (V01–V08)

Statuses: todo → in_progress → done → (blocked if waiting on user).
`Repo`: blank = this repo.
`Depends on`: only tasks whose code or decision this one needs — not "comes after".

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| V01 | SPEC: fix the open method details | | retired (ADR-VC11) | — |
| V02 | Paper vocabulary and the 500 agreement words | | retired (ADR-VC11) | — |
| V03 | `src/agreement.py`: shared neighbours, CKA, shuffled baselines | | retired (ADR-VC11) | — |
| V04 | Route agreement run on 500 words | | retired (ADR-VC11) | V01, V02, V03 |
| V05 | `src/patching.py`: last-token patch and margins | | retired (ADR-VC11) | — |
| V06 | V+2 activation patching run | | retired (ADR-VC11) | V01, V05 |
| V07 | Polysemy mini-test | | retired (ADR-VC11) | V01 |
| V08 | Write-up: FINDINGS, results page, SPEC and HANDOVER status | | retired (ADR-VC11) | V04, V06, V07 |

## Critical path

Owner confirms ADRs → V01 → V06 (longest run, about 1.5 h) → V08.

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **Route agreement on the 50 Part I concepts in en, es, ru, zh** from the saved Part V cache (no model,
  minutes). Trigger: V04's English curves are worth comparing across languages in the report.
- **Results-page sections for V+1, V+3, V+4** — they have figures but no site section. Trigger: owner asks
  for a complete results page.
- **V+2 with the Part V template (no question)** — trigger: owner wants patching on the exact Part V read-out.
- **Polysemy with photos of mouse (animal), bat, fingernail from another source** — trigger: owner wants
  more than 3 words and accepts a non-ImageNet source.
