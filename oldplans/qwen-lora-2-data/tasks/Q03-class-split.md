# Q03 — Leakage-proof class split
REPO: this · Depends: — · Status: todo
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

The benchmark only means something if the model never trains on what it is tested on. This task decides,
once and in a committed file, which ImageNet classes may be used for training and which 50 are held out
as dev classes for the learning-rate sweep, following ADR-QL05. Q05 adds the per-language name rule.

## Before / After

| | Today | After this task |
|---|---|---|
| Someone asks "which classes may the fine-tune see?" | No answer | `data/finetune/split.tsv`: every allowed class with `role` = `train` or `dev` |
| A class like "tiger shark" when "tiger" is a test word | Nothing stops it | Excluded, and a test proves the rule |
| Rerunning the builder | — | Byte-identical `split.tsv` |

**Unchanged on purpose:** `data/paper_class_names.tsv`, `data/photos/manifest.json`, `src/concepts.py`,
`N_CONCEPTS`, `SAMPLE_SEED` (shared inputs).

## Non-negotiables
- No class whose index is among the 200 rows of `data/paper_class_names.tsv` may appear in `split.tsv`.
- Word-overlap rule: lower-case every comma-separated synonym, split on spaces and hyphens; drop a pool
  class if any of its words equals any word from any synonym of the 50 test concepts
  (`sample_concepts()` → `class_name`). Words of length < 3 are ignored on both sides (so "a", "of" do
  not cause drops); record this in `## Notes` with the count it affects.
- Dev classes: 50, drawn with `np.random.default_rng(SEED)` from the pool after the overlap rule, sorted
  by `imagenet_index` before drawing.

## Context (anchors)
- `src/concepts.py` — `load_class_names` :13, `sample_concepts` :20.
- `scripts/fetch_photos.py` :26-33 — how to get the 1,000 ImageNet class names from the parquet schema
  metadata (index = position in that list).
- `src/config.py` — `DOWNLOAD_DIR`, `IMAGENET_REPO`, `IMAGENET_VAL_FILES`, `SEED`, `DATA_DIR`.
- `.ledgers/qwen-lora/DECISIONS.md` ADR-QL05.

## Files touched
- `src/ft_split.py` — create (pure functions: `words_of(class_name)`, `pool(all_names, paper_rows,
  test_rows)`, `split(pool_rows, n_dev, seed)`)
- `scripts/build_ft_split.py` — create (reads the parquet metadata, writes the TSV, prints counts)
- `tests/test_ft_split.py` — create
- `data/finetune/split.tsv` — create (columns `imagenet_index, wnid, class_name, english, role`;
  `english` = first synonym; `wnid` from `paper_class_names.tsv` is not available for non-paper classes,
  so take it from the parquet metadata if present, else leave the column out and note it)

## Steps
- [ ] Write `src/ft_split.py` with the three pure functions and a module docstring citing ADR-QL05.
- [ ] Write `scripts/build_ft_split.py` (docstring with the run command, like other scripts).
- [ ] Tests: (1) a paper class never survives; (2) "tiger shark" is dropped when "tiger" is a test word;
      (3) "tiger shark" survives when no test word matches; (4) short words ("of") never cause a drop;
      (5) `split` is deterministic and returns exactly `n_dev` dev rows; (6) negative case — removing the
      overlap rule lets "tiger shark" through (proves the rule is what drops it).
- [ ] Run the builder; print pool size, dropped-by-overlap count with 10 examples, train and dev counts.
- [ ] Run it twice and compare with `cmp`.
- [ ] Hygiene: check `git status --porcelain`: no `.env`, `cache/`, weights, adapters or `*.npz` staged (the `verify-data-hygiene` skill was removed on 2026-11-25, PR #6).

## Definition of done
- `data/finetune/split.tsv` exists, about 750 train + 50 dev rows (exact numbers in Notes).
- No row's index is in `paper_class_names.tsv`; no row shares a word (length ≥ 3) with a test synonym.

## Verification
```bash
t=$(mktemp) && .venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_ft_split && cp data/finetune/split.tsv "$t" && .venv/bin/python -m scripts.build_ft_split && cmp data/finetune/split.tsv "$t" && .venv/bin/python - <<'EOF'
import csv
from src.concepts import load_class_names, sample_concepts
from src.ft_split import words_of
rows = list(csv.DictReader(open("data/finetune/split.tsv", encoding="utf-8"), delimiter="\t"))
paper = {r["imagenet_index"] for r in load_class_names()}
test_words = set().union(*(words_of(c["class_name"]) for c in sample_concepts()))
assert not any(int(r["imagenet_index"]) in paper for r in rows)
assert not any(words_of(r["class_name"]) & test_words for r in rows)
print("split ok:", sum(r["role"] == "train" for r in rows), "train,", sum(r["role"] == "dev" for r in rows), "dev")
EOF
```

Expected: tests pass, `cmp` silent, `split ok: ~750 train, 50 dev`.

## Notes
