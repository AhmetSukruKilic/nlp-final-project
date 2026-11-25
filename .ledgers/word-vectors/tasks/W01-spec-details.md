# W01 — SPEC: fix the open method details before any run
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, sections E0, A (A3 only), B and D (D1 only) — the "Details fixed" write-down.

SPEC Part II fixes the method but leaves gaps (which English vocabulary, which words B1 is scored on,
ridge strength, what D1 does with a constant feature, where A3's rows go). This task gets the owner's
yes or change on each proposed ADR, appends a superseding ADR for any change, and writes the result
into SPEC as "Details fixed 2026-MM-DD, before the run" paragraphs, the way V+1 to V+4 are written.
W07, W08 and W09 must not run before this lands.

## Before / After

| | Today | After this task |
|---|---|---|
| Someone reading SPEC B asks "what is P@1 scored on?" | Not stated; four readings possible | One paragraph: test-split words covered by fastText, all 7,783 English candidates, same set for every method |
| Someone reading SPEC E0 asks "where are the MUSE files and how do I load them?" | Only the URLs | `src/vocab.py` `load_muse`, `.downloads/muse/`, the file names, `data/vocab/pairs_<l>.tsv` |
| A reviewer checks whether a D1 or A3 detail was chosen after seeing results | Cannot tell | SPEC paragraph dated before the first run of W07–W09 |
| The owner disagrees with a proposed ADR | Nothing records it | A superseding ADR in DECISIONS.md, and SPEC states the owner's choice |

**Unchanged on purpose:** SPEC Part I (lines 1-89), Part V and V+, the metric names and the existing
output column lists (extra columns are added after them, never renamed), the "Out of scope" section
(qwen-lora Q01 owns that edit).

## Non-negotiables
- Do not decide for the owner. Ask about each proposed ADR (ADR-WV03, 06, 07, 08, 10, 11, 12) one at a
  time; record the answer. A change = a new ADR-WV entry that supersedes; never edit the old one.
- Write only inside E0 (lines 155-180), A3 (lines 190-194 plus a new paragraph after line 199), B (lines
  201-223) and D1 (lines 246-251), plus the "Order and split" new-code list (lines 392-396) if module names
  changed. Nothing else in SPEC.md.
- `SPEC.md` is also edited by qwen-lora Q01 and Q14 and likely by zeroshot-layers: do not run this task
  while one of those is `in_progress`; rebase before the PR.

## Context (anchors)
- `SPEC.md`
  - E0 :155-180 — filter :163-165, word properties :166-168, cache :169-171, centering :172, fastText
    :173-175, form baseline :176-177.
  - A3 :190-194, A output :197 (`intrinsic.csv`), A done-when :199.
  - B :201-223 — B2 :208-210, metrics :213, baselines :214-215, controls :216-218, output :219-220.
  - D1 :246-251, D output :256-257.
  - The style to copy: V+1 "Details fixed 2026-11-22, before the run" :325-333.
- `.ledgers/word-vectors/DECISIONS.md` — ADR-WV02 to ADR-WV12 hold the text to transcribe.

## Files touched
- `SPEC.md` — edit (E0, A3, B, D1 paragraphs; new-code list only if module names changed)
- `.ledgers/word-vectors/DECISIONS.md` — edit (append only, only if the owner changes a proposed ADR)

## Steps
- [ ] Ask the owner about each proposed ADR in turn (WV03, WV06, WV07, WV08, WV10, WV11, WV12); for
      WV11 also ask whether the A1/A2 plan's author agrees. Note each answer in `## Notes`.
- [ ] For every change, append a superseding ADR-WV entry (template in `templates.md`, `Context` names
      what the owner said).
- [ ] E0: add a "Details fixed" paragraph: `src/vocab.py` `load_muse` and `.downloads/muse/`
      (ADR-WV02), per-pair filter, shared English union, max-over-targets similarity, `pairs_<l>.tsv`,
      measured counts (ADR-WV03), cache format and the build/embed split (WV04), fastText streaming and
      `vocab_fasttext_<lang>.npz` (WV05), `char_wb` tf-idf, not centered (WV06).
- [ ] A3: paragraph with `src/space_compare.py`, `intrinsic_a3.csv`, partial Spearman by rank
      residualization, Mantel by permuting the vision model's labels (WV11).
- [ ] B: evaluation set and candidates (WV07), B2 preprocessing, nested subsets, ridge CV grid, vision
      models only (WV08), the `split_group` names, `ci_low, ci_high` (WV12), B3 deferred (WV01).
- [ ] D1: outcome over all 3,000 kept words, constant features dropped, `C=1.0`, bootstrap redraws,
      skip rule, extra columns `n, n_pos`, `font_size` from `fit_font_size` (WV10).
- [ ] Update the Part II status line only if the owner asks (W10 does it otherwise).

## Definition of done
- Every gap listed in ADR-WV03 and WV05 to WV12 has one dated sentence or paragraph in SPEC Part II.
- Every owner change is an appended ADR; no past ADR is edited.
- SPEC Part I, V and V+ are byte-for-byte unchanged.

## Verification
```bash
.venv/bin/python -m pytest -q tests && miss=0 && for s in 'load_muse' '.downloads/muse/' 'pairs_<l>.tsv' 'vocab_fasttext_<lang>.npz' 'char_wb' 'intrinsic_a3.csv' 'Details fixed 2026-'; do grep -qF -- "$s" SPEC.md || { echo "missing in SPEC.md: $s"; miss=1; }; done && test "$miss" = 0 && echo "SPEC details present" && git diff "$(git merge-base HEAD origin/main)" -- SPEC.md | grep -E '^-[^-]'
```

Expected: tests pass, no "missing" line, `SPEC details present`. The last part prints every SPEC line
the branch removed or replaced (it exits 1 when there are none, which is fine); read them: each must be
inside E0, A3, B or D1. (If the owner renamed
`intrinsic_a3.csv` or `pairs_<l>.tsv` in a superseding ADR, the grep for that string fails: record the
new ADR in Notes and grep the new name by hand; do not edit this command.)

## Notes
