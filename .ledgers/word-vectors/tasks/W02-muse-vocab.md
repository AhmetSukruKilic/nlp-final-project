# W02 — MUSE dictionaries and vocabulary tables (E0, FROZEN contract)
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, E0 "Dictionaries", "Filter" and "Word properties" (SPEC lines 159-168).

Replaces hand translations with public MUSE dictionaries: downloads them once into the shared
`.downloads/muse/`, filters them, and writes the four vocabulary tables and three pair lists that every
other task reads. It also delivers the frozen `load_muse` interface that `.ledgers/zeroshot-layers/`
task C imports. The vision embeddings of these words are W04; fastText and n-grams are W05.

## Before / After

| | Today | After this task |
|---|---|---|
| zeroshot-layers C needs the English → Spanish dictionary | No code, no file | `from src.vocab import load_muse; load_muse("en", "es", "full")` returns `{english: [spanish, …]}` from `.downloads/muse/en-es.txt` |
| A teammate asks "which Spanish words are in the experiment, and how frequent are they?" | Only 50 hand-translated words (`data/translations.tsv`) | `data/vocab/es.tsv`: 3,000 words (2,000 train, 1,000 test) with `zipf`, `length`, `spelling_similarity` |
| B needs "is `perro` → `dog` correct?" | Nothing | `data/vocab/pairs_es.tsv` lists every passing pair; `dog` is a target of `perro` |
| Running the builder twice, or after qwen-lora Q05 downloaded `en-es.txt` | — | Same files byte for byte; an existing MUSE file is not downloaded again |

**Unchanged on purpose:** `data/translations.tsv`, `src/concepts.py`, `src/spelling.py` (used, not
edited), `.gitignore` (`.downloads/` is already ignored at :26-27), `scripts/setup.sh`.

## Non-negotiables
- The MUSE function signatures and file names are the FROZEN contract in PLAN.md. Implement exactly:
  `MUSE_DIR = DOWNLOAD_DIR / "muse"`; `MUSE_URL = "https://dl.fbaipublicfiles.com/arrival/dictionaries/{src}-{tgt}{suffix}.txt"`;
  `MUSE_SPLITS = {"full": "", "train": ".0-5000", "test": ".5000-6500"}`;
  `muse_path(src: str, tgt: str = "en", split: str = "train", root: Path = MUSE_DIR) -> Path`;
  `fetch_muse(src, tgt="en", split="train", root=MUSE_DIR) -> Path`;
  `load_muse(src, tgt="en", split="train", root=MUSE_DIR) -> dict[str, list[str]]`.
- `fetch_muse` downloads only when the file is missing or empty, writes `<name>.part` and renames
  (`os.replace`), so it is safe next to qwen-lora Q05 writing the same folder. Use `urllib.request`
  (no new dependency).
- `load_muse` does no filtering and no case change; it splits each line on any whitespace, skips lines
  without exactly two fields, keeps targets in file order and drops duplicate targets.
- Filter (ADR-WV03) lives in `keep_pair(src, tgt) -> bool`: both `str.isalpha()`, 3 to 12 characters,
  equal to their own `.lower()`. One token is implied by `isalpha` (no spaces).
- Tests never touch the network: they write tiny dictionary files into `tmp_path` and pass `root=`.
- `requirements.txt` is also edited by qwen-lora Q04, Q07, Q13: do not run this task while one of those
  is `in_progress`; append lines at the end and rebase before the PR.

## Context (anchors)
- SPEC.md :159-168 (dictionaries, filter, word properties), :230-231 (C's use of the en-`l` dictionary).
- `src/config.py` — `DOWNLOAD_DIR` :40, `DATA_DIR` :12, `LANG_NAMES` :53.
- `src/spelling.py` — `spelling_similarity(word, english)` :24; raises on a word with no letters (cannot
  happen after `keep_pair`).
- `src/concepts.py` :13-17 — the TSV reading style (`csv.DictReader(…, delimiter="\t")`, UTF-8).
- `wordfreq.zipf_frequency(word, lang)` with `lang` in `en, es, fr, ru`; returns 0.0 for unknown words.
- Measured 2026-11-25 (REFERENCE.md "External data"): passing distinct source words es 4,846 / 1,427,
  fr 4,852 / 1,436, ru 4,743 / 1,400 (train / test); kept 2,000 / 1,000 each; English union 7,783.
- qwen-lora Q05 (`.ledgers/qwen-lora-2-data/tasks/Q05-training-names.md`) downloads `en-{es,ru,ar}.txt` into
  the same `.downloads/muse/`; same names, same URLs.

## Files touched
- `src/vocab.py` — create (`MUSE_DIR`, `MUSE_URL`, `MUSE_SPLITS`, `muse_path`, `fetch_muse`, `load_muse`,
  `keep_pair`, `select_sources(pairs, cap)`, `english_vocab(pairs_by_lang)`, `word_rows(...)`,
  `VOCAB_DIR = DATA_DIR / "vocab"`, `VOCAB_LANGS = ("en", "es", "fr", "ru")`, `SOURCE_LANGS = ("es", "fr", "ru")`,
  `load_vocab(lang) -> list[dict]`, `load_pairs(lang) -> dict[str, list[str]]`)
- `scripts/build_vocab.py` — create (`--fetch-only`; docstring credits MUSE, CC BY-NC 4.0)
- `tests/test_vocab.py` — create
- `requirements.txt` — edit (append `wordfreq>=3.1` and `scikit-learn>=1.4`, ADR-WV09)
- `data/vocab/en.tsv`, `data/vocab/es.tsv`, `data/vocab/fr.tsv`, `data/vocab/ru.tsv` — create
- `data/vocab/pairs_es.tsv`, `data/vocab/pairs_fr.tsv`, `data/vocab/pairs_ru.tsv` — create

## Steps
- [ ] Append the two packages to `requirements.txt`; `.venv/bin/pip install -q -r requirements.txt`.
- [ ] Write the MUSE part of `src/vocab.py` exactly as the contract says.
- [ ] Write `keep_pair`, `select_sources` (first `cap` distinct passing source words in file order, with
      their passing targets), `english_vocab` (sorted union of targets).
- [ ] `word_rows`: source tables `word, split, zipf, length, spelling_similarity` (zipf rounded to 2
      decimals, similarity = max over targets, 4 decimals), in file order, train rows first; `en.tsv`
      sorted, `split = target`, `spelling_similarity` empty.
- [ ] `scripts/build_vocab.py`: `--fetch-only` fetches `{es,fr,ru}-en` train and test and `en-{es,fr,ru}`
      full, then exits; default also writes the seven TSVs and prints per language: passing distinct
      source words, kept train/test, targets, identical-spelling count; and the English vocabulary size.
- [ ] Tests (`tests/test_vocab.py`): `muse_path` names for all three splits and `ValueError` on a bad
      split; `load_muse` on a tmp file with a tab line, a space line, a three-field line (skipped), a
      duplicate target (dropped), target order kept; `fetch_muse` does not call the network when the file
      exists (monkeypatch `urllib.request.urlopen` to raise); `keep_pair` accepts `perro dog`,
      `ñandú rhea`, `собака dog`, rejects `de of` (too short), `Paris paris` (upper case), `co-op coop`,
      a 13-letter word, `abc1 abc`; `select_sources` caps at distinct source words and keeps all
      passing targets; similarity is the max over targets (negative case: the first target is not
      the closest).
- [ ] Run the builder; check the printed counts against REFERENCE.md (2,000 / 1,000 per language;
      7,783 English) and explain any difference in Notes.
- [ ] Hygiene: check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- `load_muse("en", "es", "full")` works from a fresh clone (downloads once), and from a clone where
  qwen-lora Q05 already put `en-es.txt` there (no download).
- Seven TSVs committed; a rerun reproduces them byte for byte.
- `tests/` grows by `test_vocab.py`; all tests pass.

## Verification
```bash
.venv/bin/pip install -q -r requirements.txt && .venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_vocab && t=$(mktemp -d) && cp -R data/vocab "$t/" && .venv/bin/python -m scripts.build_vocab && diff -r data/vocab "$t/vocab" && .venv/bin/python - <<'EOF'
import csv
from src.vocab import load_muse, muse_path, MUSE_DIR
for l in ("es", "fr", "ru"):
    rows = list(csv.DictReader(open(f"data/vocab/{l}.tsv", encoding="utf-8"), delimiter="\t"))
    assert list(rows[0]) == ["word", "split", "zipf", "length", "spelling_similarity"], list(rows[0])
    n = {s: sum(r["split"] == s for r in rows) for s in ("train", "test")}
    assert n == {"train": 2000, "test": 1000}, (l, n)
    assert len({r["word"] for r in rows}) == 3000, l
    assert muse_path("en", l, "full") == MUSE_DIR / f"en-{l}.txt" and muse_path("en", l, "full").stat().st_size > 1_000_000
    assert len(load_muse("en", l, "full")) > 1000
en = list(csv.DictReader(open("data/vocab/en.tsv", encoding="utf-8"), delimiter="\t"))
print("english vocabulary", len(en), "| frozen contract ok")
EOF
```

Expected: tests pass, `diff -r` silent, one line `english vocabulary 7783 | frozen contract ok` (a
different count is allowed only if Notes explains it).

## Notes
