# Vision word vectors as a word-embedding model — State

Last updated: 2026-11-25
Last session ended: **Ledger written, no task started.** Planning session (no owner interrogation: SPEC
Part II fixes the method) wrote ADR-WV01 to ADR-WV14; eight of them fill gaps SPEC leaves open and are
marked "proposed, confirm with owner" (see Open blockers). Starting point: `main` at `e30ecd4`, 51 tests
pass with `.venv/bin/python -m pytest -q tests`. All MUSE and fastText URLs answered HTTP 200 to
`curl -sI` on 2026-11-25 (sizes in `REFERENCE.md`). The six small MUSE split files were fetched once to a
scratch folder to measure filter yield: each language keeps exactly 2,000 train + 1,000 test source
words, the English union is 7,783 words, so the vision cache is 16,783 images per model (SPEC said about
15,000). `wordfreq` and `scikit-learn` are not installed yet (W02 adds them).

## Execution protocol (follow exactly)

Read this file → read `REFERENCE.md` once → read only the current task's file → do the work, ticking
checkboxes → run the task's `## Verification` command verbatim → fill in the task's `## Notes` → update
this file's ledger row, "Current task" pointer, and "Last session ended" line → commit as
`W{NN}: <title>` → **STOP. Do not roll into the next task.**

## Current task

**W02 — MUSE dictionaries and vocabulary tables** (this repo).
First because it is the frozen contract `.ledgers/zeroshot-layers/` task C waits on, and every other
task here reads its output. It depends on nothing. The trap: `load_muse` does no filtering (the E0
filter is `keep_pair`), and its signature is frozen (PLAN.md); do not "improve" it. It edits
`requirements.txt`: do not run it in parallel with qwen-lora Q04, Q07 or Q13. W01 (SPEC write-down,
needs the owner) and W06 (pure functions) can run in parallel with it.

## Environment

- Mac, Apple Silicon. `.venv/` exists (Python 3.12.13, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1,
  fonttools 4.68 via matplotlib). Model weights for the three Part I models are in the Hugging Face cache.
- After W02 lands, every session runs `.venv/bin/pip install -q -r requirements.txt` once (adds
  `wordfreq`, `scikit-learn`).
- Fonts are in `data/fonts/` (gitignored; `bash scripts/setup.sh` refetches).
- Downloads land in `.downloads/muse/` (W02, about 5 MB) and `.downloads/fasttext/` (W05, about 1.9 GB
  streamed). Both are gitignored.
- W04's DINOv3-H run takes about 40 minutes: start it in the background
  (`nohup .venv/bin/python -m scripts.embed_vocab > "$(.venv/bin/python -c 'from src.config import RESULTS_DIR; print(RESULTS_DIR)')/logs/embed_vocab.log" 2>&1 &`,
  after `mkdir -p` of that `logs/` folder).

## Open blockers / decisions for the user

- **Confirm or change the proposed ADRs** ADR-WV03 (vocabulary details), WV06 (form baseline), WV07
  (B evaluation set), WV08 (B2 fitting), WV10 (D1 details), WV11 (A3 here, own file
  `intrinsic_a3.csv`), WV12 (intervals in `translation.csv`). Unblocks W01, which unblocks W07, W08, W09.
  W02 implements WV03 already; if the owner changes WV03, rerun `scripts.build_vocab` and W04.
- **A3 ownership (ADR-WV11):** the author of the A1/A2 plan should agree that A3 lives here and that
  their `run_intrinsic` concatenates `intrinsic_a3.csv` into `intrinsic.csv`. Unblocks W09.
- **MUSE licence (CC BY-NC 4.0):** W02 commits small word lists derived from MUSE
  (`data/vocab/`). Fine for a non-commercial course project with credit; owner to confirm. Unblocks
  merging W02's PR, not its work.

## Task ledger (W01–W10)

Statuses: todo → in_progress → done → (blocked if waiting on user).
`Repo`: blank = this repo.
`Depends on`: only tasks whose code this one needs — not "comes after".

| ID | Title | Repo | Status | Depends on |
|----|-------|------|--------|------------|
| W01 | SPEC: fix the open method details before any run | | todo | — |
| W02 | MUSE dictionaries and vocabulary tables (E0, FROZEN contract) | | todo | — |
| W03 | Fitted font size and the glyph coverage test (E0) | | todo | W02 |
| W04 | Vision embedding cache for the vocabulary (E0) | | todo | W02 |
| W05 | fastText and character n-gram reference vectors (E0) | | todo | W02, W04 |
| W06 | Translation maths on synthetic data | | todo | — |
| W07 | Translation run: B1, B2, baselines, splits | | todo | W01, W02, W04, W05, W06 |
| W08 | Which words translate: D1 logistic regression | | todo | W01, W02, W03, W04, W05, W06 |
| W09 | Space comparison with fastText: A3 | | todo | W01, W02, W04, W05 |
| W10 | Write-up: FINDINGS section and results page | | todo | W07, W08, W09 |

E0 = W02 to W05. `.ledgers/zeroshot-layers/` task C needs only W02.

## Critical path

W02 → W04 (40-minute run) → W05 → W07 → W10. W01 needs the owner and must be done before W07.

## FROZEN contract (E0 → `.ledgers/zeroshot-layers/` task C)

Provided by W02; full text in PLAN.md "FROZEN contract" and ADR-WV02.

- `src/vocab.py`: `MUSE_DIR` (= `.downloads/muse/`), `MUSE_URL`, `MUSE_SPLITS = {"full": "",
  "train": ".0-5000", "test": ".5000-6500"}`, `muse_path(src, tgt="en", split="train", root=MUSE_DIR)`,
  `fetch_muse(...)`, `load_muse(src, tgt="en", split="train", root=MUSE_DIR) -> dict[str, list[str]]`.
- Zeroshot-layers C calls `load_muse("en", l, "full")` for `l` in `es, fr, ru` →
  `.downloads/muse/en-{l}.txt`. The default `split` is `"train"` (E0's main use), so callers pass
  `"full"` explicitly; zeroshot-layers ADR-ZL08 writes the default as `"full"` — its calls are
  compatible because they pass the split, but its text should be reconciled.
- `.venv/bin/python -m scripts.build_vocab --fetch-only` fetches all nine MUSE files and builds nothing.
- Until W02 is merged, a zeroshot-layers task may not import `src.vocab`; it waits.

## Related ledgers (not blocking)

- `.ledgers/crosslang-cosine/` C03 runs the same nearest-neighbour translation on the 50 test concepts in
  minutes (`crosslang_embeddings.csv`). W07 records it as a preview before its run; W10 and crosslang C10
  each compare the two scales.

## Cross-ledger file conflicts (never run these in parallel)

| File | This ledger | qwen-lora | Note |
|---|---|---|---|
| `requirements.txt` | W02 | Q04, Q07, Q13 (conditional) | append lines; rebase before PR |
| `SPEC.md` | W01, W10 (status line) | Q01, Q14 | zeroshot-layers likely too |
| `FINDINGS.md` | W10 | Q14 | section number = next free one at the time |
| `HANDOVER.md` | W10 | Q14 | |
| `scripts/build_site.py`, `site/template.html`, `site/index.html` | W10 | Q02 (conditional), Q14 | |
| `.downloads/muse/` (not a tracked file) | W02 writes `{es,fr,ru}-en.*`, `en-{es,fr,ru}.txt` | Q05 writes `en-{es,ru,ar}.txt` | same name = same URL; atomic writes make it safe |
| `.gitignore`, `scripts/setup.sh` | not edited (ADR-WV14) | Q04, Q06, Q07, Q08 | |

Inside this ledger, tasks listing the same file: `src/render.py` / `tests/test_render.py` (W03 only),
`src/wordvec.py` (W04 creates, W05 only imports). W07, W08, W09 touch disjoint files and can run in
parallel once their dependencies are done.

## Backlog (deferred, unnumbered — promote to a task when its trigger fires)

- **B3 photo pivot** (SPEC line 211) — needs the 200 classes' photo means. Trigger: zeroshot-layers has
  written its 200-class photo embeddings (ADR-WV01).
- **Combine `intrinsic_a3.csv` with the A1/A2 plan's `intrinsic_a12.csv` into SPEC's `intrinsic.csv`**
  (`.ledgers/plans/intrinsic-eval.md` proposes `intrinsic_a12.csv`) — trigger: both files exist
  (ADR-WV11).
- **Native check of a sample of MUSE pairs** — MUSE has known noise (proper nouns, identical-string
  pairs). Trigger: W07 examples show many wrong "correct" targets.
