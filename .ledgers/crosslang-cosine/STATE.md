# Cross-language cosine ledger — State

Last updated: 2026-11-25
Last session ended: **Parallel run in progress on Kenji's Mac** (controller + lanes, see
`split-run/run-ledger.md`). C01 done and merged (SPEC section X, picture stage "pending owner"). ADR-XL12
appended (C11 npz also stores `mean__text_{lang}`). Kenji's Part I rerun does **not** match Ahmet's
`metrics.csv`: Pillow on this Mac has no raqm (fribidi missing), so Arabic word images render reversed and
unjoined (Open blockers 3). Qwen runs (C11 full run, C06) are to happen on Ahmet's Mac (Kenji's decision).
Prior: **Ledger written, no task started.** A planning agent read the owner's brief,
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

**Parallel run (2026-11-25):** a controller session runs lanes; read `split-run/run-ledger.md` and
`git log` before picking anything. Done: C01, C02; C11 code merged (run pending on Ahmet's Mac, see its Notes "Run on Ahmet's Mac"). In flight: ADR-XL13 fix + C03 phase 1 (lane A), C06 code + raqm guard (lane C). Next: C07 (lane B, after the bridge cache).

**C11 — Shared Qwen embedding extraction** (this repo). First, because the Qwen ledgers wait for it:
`.ledgers/qwen-lora-1-gate/` Q15 (the training gate) imports `src/qwen_states.py` and scores its npz, and
`.ledgers/qwen-lora-4-eval/` Q16 calls the same functions on adapters (ADR-XL11). C01 and C02 can run in
parallel with it. Trap: the frozen interface in C11 is a contract with another person's ledger; get it
merged to `main` early and tell Uffe.

## Environment

- `.venv` exists (`bash scripts/setup.sh` made it); run everything as `.venv/bin/python -m ...` from the
  repo root.
- Part I embeddings, Part V states, and the bridge cache are on the owner's Mac under
  `results/ahmetsukrukilic/embeddings/` (see REFERENCE "Inputs on disk"). On another machine:
  `python -m scripts.run_core` first (and C04/C05/C06 need Qwen; C07/C08 need the bridge cache, which
  `scripts/generate.py` builds with downloads — ask the owner before that).
- The unCLIP decoder and Qwen2.5-VL-3B are already in the Hugging Face cache on the owner's Mac.
- Kenji's Mac (M3 Pro, 18 GB, 2026-11-25): `.venv` made by `setup.sh` (transformers 5.24.1, torch 2.15.0,
  Pillow 13.0.0); Part I embeddings and the bridge cache regenerated under `results/k3ngi-b/embeddings/`.
  No Qwen here (float32 needs about 15 GB). Pillow needs raqm for Arabic: check
  `.venv/bin/python -c "from PIL import features; print(features.check('raqm'))"` prints True before any
  run that renders words (`brew install fribidi` provides it).

## Blocked by other ledgers

- Nothing. Since ADR-XL11, C04 and C05 read C11's npz instead of waiting for qwen-lora Q02/Q15.
- **This ledger blocks:** `.ledgers/qwen-lora-1-gate/` Q15 and `.ledgers/qwen-lora-4-eval/` Q16 (both import
  C11's `src/qwen_states.py`; Q15 also reads its npz). Merge C11 to `main` as soon as it is done.
- **Machine lock, not a dependency:** C11 (~1.5–2 h Qwen), C06 (Qwen, ~25 min) and C08 (unCLIP, ~80 min)
  must not run while any other Qwen job runs (qwen-lora Q02, Q15, Q16; vlm-completion V04, V06) — and
  never together.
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
3. **Arabic rendering on Kenji's Mac** (2026-11-25) — Pillow 13.0.0 there has no raqm because fribidi is
   missing, so Arabic word images render left-to-right with unjoined letters (seen in `words.png` against
   Ahmet's); Latin/Cyrillic spacing differs slightly too. Kenji's Part I rerun differs from Ahmet's
   `metrics.csv` by up to 0.08 rank-1 (CLIP `ar_en` 0.02 vs 0.10). Needs `brew install fribidi` by Kenji,
   then a `run_core` rerun that matches Ahmet's numbers. Blocks the C03 and C07 runs and the commit of the
   Part I rerun; does not block code.

## Task ledger (C01–C11)

Statuses: todo → in_progress → done → (blocked if waiting on user) → retired.
`Depends on`: only tasks whose code, output or decision this one needs; `(1-gate)` names
`.ledgers/qwen-lora-1-gate/`.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| C01 | SPEC section X: cross-language agreement of outputs | | done | — |
| C02 | Scoring module `src/crosslang.py` with tests | | done | — |
| C03 | Embeddings: Part I image models, 21 language pairs | | todo | C01, C02 |
| C04 | Embeddings: Qwen LM layers 0–36, seven languages | | todo | C03, C11 |
| C05 | Embeddings: Qwen vision stages S0–S2 | | todo | C03, C11 |
| C06 | Text generator: Qwen next-token output and replies | | todo | C01, C02 |
| C07 | Image generator: bridge stage (no drawing) | | todo | C01, C02 |
| C08 | Image generator: draw, re-encode and label 400 pictures | | blocked | C07; owner confirms ADR-XL07 |
| C09 | Where agreement appears or disappears (flow) | | todo | C03, C04, C05, C06, C08 |
| C10 | FINDINGS and results-page section | | todo | C09 |
| C11 | Shared Qwen embedding extraction (blocks qwen-lora Q15, Q16) | | in_progress (code done, run pending on Ahmet's Mac) | — |

## Critical path

C11 (first: qwen-lora Q15 waits for it) → C04, C05; C01 → C03 → C09 → C10; C08 (owner go-ahead, ~80 min) is the longest single run.
Can start now: C01, C02; then C03, C06, C07 in parallel (C06 holds the Qwen lock).

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **`setup.sh` does not check raqm** (project-wide, not this ledger's files) — trigger: fired 2026-11-25 on
  Kenji's Mac (Open blockers 3). A one-line check in `scripts/setup.sh` or `src/render.py` that refuses to
  render Arabic without raqm; needs the owner's agreement (shared script).
- **C02's verification command** has `pytest -q ... -v`, which cancel, so `grep -c PASSED` prints 0 for any
  code (with `-v` alone: 17 PASSED). Left as written; fix the command if the task is ever rerun.
- **C09 before it runs** (from C01's review): its "leave S0-S2 out if Q15 failed" deviation is stale since
  ADR-XL11 (S0-S2 come from C11) and is in no ADR; ADR-XL10 puts reply/label in "a second panel" while
  C09's task file says "two panels (text path, picture path)". Settle both with one ADR before C09's run.

- **Qwen adapters (Q16) through the same scorer** — trigger: qwen-lora Q16 done and the owner asks whether
  fine-tuning changed cross-language agreement.
- **More decoder seeds** — trigger: C08's per-pair intervals are too wide to tell picture from bridge.
- **CLIP-B/16 through a bridge** — trigger: owner wants a second picture path; needs its own bridge cache
  (downloads; owner go-ahead).
