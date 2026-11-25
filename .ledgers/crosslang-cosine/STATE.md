# Cross-language cosine ledger — State

Last updated: 2026-11-25
Last session ended: **Ledger written, no task started.** A planning agent read the owner's brief,
`src/compare.py`, `src/vlm.py`, `scripts/run_core.py`, `scripts/run_behaviour.py`, `scripts/generate.py`,
`scripts/nn_decode.py`, `docs/diffusion-decode.md`, the Qwen gate ledger (Q02, Q15) and the npz keys on
disk, and wrote C01-C10 with ten ADRs (ADR-XL01-XL10). Two are **proposed, confirm with owner**: XL07
(decode 50 concepts × 7 languages, against SPEC's "8-concept illustration" line) and XL08 (do not commit
the ~400 single PNGs). Facts found: Part V npz holds en/es/ru/zh only; Q15 does not fix its npz key
names; only 40 pilot JPEGs are on disk, no nn_decode PNGs; `results/*/core/generated/` is no longer
gitignored. `pytest -q tests`: 51 passed.

## Execution protocol (follow exactly)

Read this file → read `REFERENCE.md` once → read only the current task's file → check "Blocked by other
ledgers" and "Shared files" below → do the work, ticking checkboxes → run the task's `## Verification`
command verbatim → fill in the task's `## Notes` → update this file's ledger row, "Current task" pointer
and "Last session ended" line → commit as `C{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**C01 — SPEC section X: cross-language agreement of outputs** (this repo).
First because no run may happen before its method is in `SPEC.md` (fixed before seen). C02 (scoring
module) has no dependency and may run in parallel; it touches no shared file. Trap: `SPEC.md` is edited
by five other ledgers' tasks; check none of them is `in_progress` first, and do not write the
Out-of-scope amendment for the pictures unless the owner has confirmed ADR-XL07.

## Environment

- `.venv` exists (`bash scripts/setup.sh` made it); run everything as `.venv/bin/python -m ...` from the
  repo root.
- Part I embeddings, Part V states, and the bridge cache are on the owner's Mac under
  `results/ahmetsukrukilic/embeddings/` (see REFERENCE "Inputs on disk"). On another machine:
  `python -m scripts.run_core` first (and C04/C05/C06 need Qwen; C07/C08 need the bridge cache, which
  `scripts/generate.py` builds with downloads — ask the owner before that).
- The unCLIP decoder and Qwen2.5-VL-3B are already in the Hugging Face cache on the owner's Mac.

## Blocked by other ledgers

- **C04 ← Q02 (qwen-lora-1-gate)**: needs the 7-language `vlm_qwen25_vl_3b.npz`. Today it holds
  en/es/ru/zh only. Check `.ledgers/qwen-lora-1-gate/STATE.md` row Q02 = `done`, then
  `np.load(EMBEDDINGS_DIR / "vlm_qwen25_vl_3b.npz").files` contains `last__pixels_ar`.
- **C05 ← Q15 (qwen-lora-1-gate)**: needs `vlm_stages_qwen25_vl_3b.npz` (S0-S2 word-image states,
  7 languages). Q15 depends on Q02.
- **Machine lock, not a dependency:** C06 (Qwen, ~25 min) and C08 (unCLIP, ~80 min) must not run while
  any other Qwen job runs (qwen-lora Q02, Q15, Q16; vlm-completion V04, V06) — and never together.
  Q02 rewrites `vlm_qwen25_vl_3b.npz`; never read it (C04) while Q02 is `in_progress`.
- This ledger blocks nothing in other ledgers.
- **Related, not blocking:** `.ledgers/word-vectors/` W07 uses C03's `crosslang_embeddings.csv` (es/fr/ru → en)
  as a small-scale preview of its 3,000-word translation run; C10 cites W07's `translation.csv` if it exists.

## Shared files (do not run in parallel)

- `SPEC.md` (C01) is also edited by qwen-lora Q01/Q14, vlm-completion V01/V08, word-vectors W01/W10,
  zeroshot-layers Z02/Z07 — never at the same time.
- `FINDINGS.md`, `scripts/build_site.py`, `site/template.html`, `site/index.html` (C10) are also edited by
  qwen-lora Q02/Q14, vlm-completion V08, word-vectors W10, zeroshot-layers Z03/Z09 — never at the same
  time. FINDINGS section number: take the next free `### N.` at the time of writing.
- `results/<user>/core/generated/dinov3_h/nn_decode/` (C08) is the same picture cache `scripts/nn_decode.py`
  uses; do not run `nn_decode` and C08 together.
- Inside this ledger: `src/crosslang.py` + `tests/test_crosslang.py` (C02 only);
  `scripts/run_crosslang_embed.py` + `crosslang_embeddings*.csv` (C03, C04, C05 — serial);
  `scripts/run_crosslang_pictures.py` + `crosslang_pictures*.csv` (C07, C08 — serial).

## Open blockers / decisions for the user

1. **ADR-XL07 (proposed)** — allow the 50-concept × 7-language unCLIP decode (inference only, ~400
   pictures, ~80 min), amending SPEC "Out of scope: The diffusion pictures stay an 8-concept
   illustration", and run it without waiting for the deferred plan's ceiling condition
   (`.ledgers/plans/diffusion-full-run.md`). Unblocks C08 and the Out-of-scope edit in C01.
2. **ADR-XL08 (proposed)** — do not commit the ~400 single PNGs (~150 MB) under
   `generated/dinov3_h/nn_decode/`; commit CSVs, figures and one contact sheet. Unblocks C08's commit.
   (If the owner wants them committed or ignored instead, append an ADR.)

## Task ledger (C01–C10)

Statuses: todo → in_progress → done → (blocked if waiting on user) → retired.
`Depends on`: only tasks whose code, output or decision this one needs; `(1-gate)` names
`.ledgers/qwen-lora-1-gate/`.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| C01 | SPEC section X: cross-language agreement of outputs | | todo | — |
| C02 | Scoring module `src/crosslang.py` with tests | | todo | — |
| C03 | Embeddings: Part I image models, 21 language pairs | | todo | C01, C02 |
| C04 | Embeddings: Qwen LM layers 0–36, seven languages | | todo | C03, Q02 (1-gate) |
| C05 | Embeddings: Qwen vision stages S0–S2 | | todo | C03, Q15 (1-gate) |
| C06 | Text generator: Qwen next-token output and replies | | todo | C01, C02 |
| C07 | Image generator: bridge stage (no drawing) | | todo | C01, C02 |
| C08 | Image generator: draw, re-encode and label 400 pictures | | blocked | C07; owner confirms ADR-XL07 |
| C09 | Where agreement appears or disappears (flow) | | todo | C03, C04, C05, C06, C08 |
| C10 | FINDINGS and results-page section | | todo | C09 |

## Critical path

C01 → C03 → (Q02 → C04) → (Q15 → C05) → C09 → C10; C08 (owner go-ahead, ~80 min) is the longest single run.
Can start now: C01, C02; then C03, C06, C07 in parallel (C06 holds the Qwen lock).

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **Qwen adapters (Q16) through the same scorer** — trigger: qwen-lora Q16 done and the owner asks whether
  fine-tuning changed cross-language agreement.
- **More decoder seeds** — trigger: C08's per-pair intervals are too wide to tell picture from bridge.
- **CLIP-B/16 through a bridge** — trigger: owner wants a second picture path; needs its own bridge cache
  (downloads; owner go-ahead).
