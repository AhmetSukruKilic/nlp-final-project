# Cross-language cosine ledger — State

Last updated: 2026-11-26
Last session ended: **2026-11-27: diffusion out of scope too (ADR-XL19), C07 and C08 retired.** In scope:
C01–C03 (and C09's DINOv3-H group means).
Prior: **C14 done (2026-11-26)**: image-only scope (ADR-XL18). Every Qwen task retired (C04, C05,
C06, C11, C12, C13); FINDINGS, SPEC and the results page report only image-only models. Nothing left to run.
Prior: **C12 done (2026-11-26)**: Qwen bridge pictures. Clean-pair agreement: Qwen L36 0.515,
bridge 0.518, picture 0.193 (C08 DINOv3 picture 0.072); Mandarin pictures labelled right 0.36 (C08 0.02). Both the
encoder and the generator matter. FINDINGS not updated for C12 (a write-up task would be a new task).
Prior: **C10 done (2026-11-26)**: FINDINGS section 11 and the results-page panel
"Same concept, seven languages"; verify-findings PASS. All of C01-C10 done; C11 waits for the team-drive
upload and the merge to `main` (PR opened from `crosslang-cosine`).
Prior: **C08 done on Ahmet's Mac (2026-11-26)**: 400 pictures (394 drawn, 58 min), re-encoded
and labelled; `picture` top1 0.071 vs `bridge` 0.117 and `dino` 0.119; label agreement above chance in 6/21
pairs (all Latin/Cyrillic); outputs in `results/k3ngi-b/core/`, PNGs and npz not committed (ADR-XL16).
C09 done right after (flow: text agreement rises S0 0.03 → state L36 0.66 clean, picture path
never above 0.11 clean; `crosslang_flow.csv`/`.png`). Next: C10.
Prior (2026-11-26): **Qwen runs done on Ahmet's Mac (2026-11-26), outputs in `results/k3ngi-b/` by owner
decision** (`RESULTS_USER=k3ngi-b`). C04, C05, C06 done and verified. C11 run and reproduction done
(12 min; npz sha256 `88f01951…`), still open for the team-drive upload and the merge to `main`. C09 now waits
only for C08. Fix 9a172f4: `run_crosslang_embed`/`run_crosslang_pictures` merge into their CSVs instead of
rewriting them from the sources run (before, `--sources qwen_lm` deleted the Part I rows).
Prior (2026-11-25): **All Kenji-side lanes finished and merged on `crosslang-cosine`** (see
`split-run/run-ledger.md`). Done and verified with outputs in `results/k3ngi-b/core/`: C01, C02, C03, C07
(C07 `dino` rows match C03 `dinov3_h` `final` rows: max top1 diff 0, max gap diff 4.4e-8). Code done and
merged, waiting for Qwen/full runs on Ahmet's Mac: C11, C04, C05, C06, C09. Blocked on owner confirmation
of ADR-XL07/XL08: C08 (and C10 after C09 runs).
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

**Parallel run on Kenji's Mac complete (2026-11-25):** all three lanes merged into `crosslang-cosine`; read
`split-run/run-ledger.md`. Done: C01, C02, C03, C07. Code merged, run pending on Ahmet's Mac: C11, C04, C05,
C06, C09. Blocked on the owner (ADR-XL07/XL08): C08. Remaining after C09 runs: C10.

**Qwen runs on Ahmet's Mac complete (2026-11-26):** C04, C05, C06 done; C11 run done. Outputs are in
`results/k3ngi-b/` (run every crosslang script with `RESULTS_USER=k3ngi-b`). Reference files from Part V
(`vlm_layers.csv`, `vlm_behaviour.csv`) stay in `results/ahmetsukrukilic/core/`; verifications read them there.

**Next: finish C11** — put the npz on the team drive and write its path in C11's Notes, open the PR to
`main`, tell Uffe (qwen-lora Q15 waits; its npz is under `results/k3ngi-b/embeddings/`). **C08** is
unblocked (owner confirmed ADR-XL07/XL08 on 2026-11-26, ADR-XL15/XL16), then C09, then C10.

**C08, C09, C10 done (2026-11-26).** Next: finish **C11** (owner: team drive). **C12** done 2026-11-26 (ADR-XL17). C11 leftovers (team drive, PR to `main`) still open.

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
- **Machine lock, not a dependency:** C11 (Qwen; measured 12 min on Ahmet's Mac), C06 (Qwen; measured 38 min) and C08 (unCLIP, ~80 min)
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

1. ~~ADR-XL07 (proposed)~~ — **confirmed by owner 2026-11-26** (ADR-XL15); SPEC Out-of-scope line amended.
2. ~~ADR-XL08 (proposed)~~ — **confirmed by owner 2026-11-26** (ADR-XL16); single PNGs stay unstaged.
3. ~~Arabic rendering on Kenji's Mac~~ — **resolved 2026-11-25.** Pillow there had no raqm (fribidi
   missing), so Arabic word images rendered reversed and unjoined and the Part I rerun differed from Ahmet's
   `metrics.csv` (up to 0.08 rank-1). Kenji installed fribidi; Arabic now renders pixel-identical to Ahmet's
   and the rerun matches his `metrics.csv` on all 78 rows. Committed as Kenji's Part I rerun.

## Task ledger (C01–C14)

Statuses: todo → in_progress → done → (blocked if waiting on user) → retired.
`Depends on`: only tasks whose code, output or decision this one needs; `(1-gate)` names
`.ledgers/qwen-lora-1-gate/`.

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| C01 | SPEC section X: cross-language agreement of outputs | | done | — |
| C02 | Scoring module `src/crosslang.py` with tests | | done | — |
| C03 | Embeddings: Part I image models, 21 language pairs | | done | C01, C02 |
| C04 | Embeddings: Qwen LM layers 0–36, seven languages | | retired (ADR-XL18) | C03, C11 |
| C05 | Embeddings: Qwen vision stages S0–S2 | | retired (ADR-XL18) | C03, C11 |
| C06 | Text generator: Qwen next-token output and replies | | retired (ADR-XL18) | C01, C02 |
| C07 | Image generator: bridge stage (no drawing) | | retired (ADR-XL19) | C01, C02 |
| C08 | Image generator: draw, re-encode and label 400 pictures | | retired (ADR-XL19) | C07 |
| C09 | Where agreement appears or disappears (flow) | | done | C03, C04, C05, C06, C08 |
| C10 | FINDINGS and results-page section | | done | C09 |
| C11 | Shared Qwen embedding extraction (blocks qwen-lora Q15, Q16) | | retired (ADR-XL18) | — |
| C12 | Qwen bridge: draw pictures from Qwen's hidden states | | retired (ADR-XL18) | C08, C11 |
| C13 | Results page: the Qwen picture path (C12) | | retired (ADR-XL18) | C10, C12 |
| C14 | Image-only scope: take Qwen out of FINDINGS, SPEC and the results page | | done | — |

## Critical path

C11 (first: qwen-lora Q15 waits for it) → C04, C05; C01 → C03 → C09 → C10; C08 (owner go-ahead, ~80 min) is the longest single run.
Can start now: C01, C02; then C03, C06, C07 in parallel (C06 holds the Qwen lock).

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **`setup.sh` does not check raqm** (project-wide, not this ledger's files) — trigger: fired 2026-11-25 on
  Kenji's Mac (Open blockers 3). A one-line check in `scripts/setup.sh` or `src/render.py` that refuses to
  render Arabic without raqm; needs the owner's agreement (shared script).
- **C02's verification command** has `pytest -q ... -v`, which cancel, so `grep -c PASSED` prints 0 for any
  code (with `-v` alone: 17 PASSED). Left as written; fix the command if the task is ever rerun.

- **Qwen adapters (Q16) through the same scorer** — trigger: qwen-lora Q16 done and the owner asks whether
  fine-tuning changed cross-language agreement.
- **More decoder seeds** — trigger: C08's per-pair intervals are too wide to tell picture from bridge.
- **CLIP-B/16 through a bridge** — trigger: owner wants a second picture path; needs its own bridge cache
  (downloads; owner go-ahead).
