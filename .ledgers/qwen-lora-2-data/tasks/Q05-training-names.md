# Q05 — Training names in es, ru, ar
REPO: this · Depends: Q03, Q04 · Status: done
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

Training needs the name of every train and dev class in Spanish, Russian and 
. This task builds
`data/finetune/names.tsv` from MUSE where it is safe and from the course gateway LLM (through Q04's
`src/llm`) for the rest, records the source of every cell and applies the per-language leakage rule
(ADR-QL05, ADR-QL06). No native-speaker check (ADR-QL19).

## Before / After

| | Today | After this task |
|---|---|---|
| "What is class 'golden retriever' in Russian?" | No answer | One row in `names.tsv` with `ru` and `source_ru` (`muse` or `llm`) |
| A training name that equals a test word in the same language | — | Its cell is blanked and counted as `leak_dropped` |
| Rerunning | — | Same file; LLM answers come from `cache/llm.sqlite`, no new cost |

**Unchanged on purpose:** `data/translations.tsv` (test words; read only), `split.tsv` (Q03's output).

## Non-negotiables
- **Changed by ADR-QL20 (2026-11-26): every class goes to the LLM; MUSE's word is only a cross-check
  column `muse_{lang}`.** (Was: MUSE only when the English name is a single word and MUSE lists it; take MUSE's
  first target.) Every other row goes to the LLM with all ImageNet synonyms to fix the sense (crane bird
  vs crane machine).
- LLM calls through `src.llm.LLMClient(stage="translate")` only, JSON output validated with a pydantic
  model `{"translations": [{"imagenet_index": int, "name": str}]}`, 20 classes per call.
- Leakage rule (ADR-QL05): blank a cell whose case-folded value equals the case-folded test word in the
  same language for any of the 50 test concepts (`load_translations(lang)` values); log each case.
- Never print the API key. Budget cap in `config/llm.yaml` stays 50 HKD; print the spend at the end.

## Context (anchors)
- `.ledgers/qwen-lora-2-data/reference/llm-gateway.md` §6 — a worked translation call with a pydantic schema.
- `data/finetune/split.tsv` (Q03) — `imagenet_index, class_name, english, role`.
- `src/llm/client.py` (Q04) — `LLMClient(stage=...)`, `.complete(messages, schema=...)`.
- `src/concepts.py` — `load_translations(lang)` :29 (test words).
- MUSE: `https://dl.fbaipublicfiles.com/arrival/dictionaries/en-{es,ru,ar}.txt` — check each URL with
  `curl -sI` first; download into `.downloads/muse/` (gitignored). If one is missing, that language is
  LLM-only; record it.
- `src/config.py` — `DOWNLOAD_DIR`, `DATA_DIR`, `SEED`, `LANG_NAMES`.

## Files touched
- `src/ft_names.py` — create (pure functions: `muse_lookup(dict, english)`, `apply_leak_rule(names,
  test_words)`, `spot_sample(rows, n, seed)`, prompt builder)
- `scripts/build_ft_names.py` — create
- `tests/test_ft_names.py` — create
- `config/llm.yaml` — edit (only if the `translate` stage needs a different `max_tokens`)
- `data/finetune/names.tsv` — create (`imagenet_index, english, es, ru, ar, source_es, source_ru, source_ar`)

## Steps
- [x] Check and download the three MUSE files.
- [x] Write `src/ft_names.py`; prompt: system "You translate ImageNet class names into {Language}. Give
      the common everyday name a native speaker would use, singular, no article.", user: a JSON list of
      `{imagenet_index, synonyms}`.
- [x] Tests: MUSE used for a one-word name it lists; multi-word name goes to the LLM list; leak rule
      blanks an exact case-folded match and keeps a near-match; spot sample deterministic, 30 per language;
      schema rejects a reply missing an index (negative case).
- [x] Dry run with `--limit 20` (one LLM batch per language, live mode); read the 60 names and fix the
      prompt before the full run if any is a description instead of a name.
- [x] Full run; print counts per language and source, leak drops, empty cells, spend in HKD.
- [x] Hygiene: check `git status --porcelain`: no `.env`, `cache/`, weights, adapters or `*.npz` staged (the `verify-data-hygiene` skill was removed on 2026-11-25, PR #6).

## Definition of done
- Every train and dev class has a non-empty `es`, `ru`, `ar` cell, except leak-dropped ones (listed in Notes).
- Sources recorded; spend printed; rerun is free and identical.

## Verification
```bash
t=$(mktemp) && .venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_ft_names && cp data/finetune/names.tsv "$t" && .venv/bin/python -m scripts.build_ft_names && cmp data/finetune/names.tsv "$t" && .venv/bin/python - <<'EOF'
import csv
from src.concepts import load_translations
rows = list(csv.DictReader(open("data/finetune/names.tsv", encoding="utf-8"), delimiter="\t"))
split = {r["imagenet_index"] for r in csv.DictReader(open("data/finetune/split.tsv", encoding="utf-8"), delimiter="\t")}
assert {r["imagenet_index"] for r in rows} == split
for lang in ("es", "ru", "ar"):
    test = {w.casefold() for w in load_translations(lang).values()}
    assert not any(r[lang].casefold() in test for r in rows if r[lang]), lang
    print(lang, sum(bool(r[lang]) for r in rows), "named,", sum(r[f"source_{lang}"] == "muse" for r in rows), "from MUSE")
EOF
```

Expected: tests pass, `cmp` silent (second run served from cache), three lines with counts.

## Notes
2026-11-26 (HPClaude on DTU HPC):
- Code and tests done: `src/ft_names.py`, `scripts/build_ft_names.py`, `tests/test_ft_names.py` (7 tests:
  MUSE hit, multi-word to LLM, identity pairs skipped, MUSE file parsing, leak rule exact vs near match,
  batches of 20 with all synonyms in the prompt, schema rejects a missing index or an empty name).
- MUSE files present (en-es 112,580 lines, en-ru 53,186, en-ar 33,663), in `.downloads/muse/`.
  One-word English names MUSE covers: es 172, ru 159, ar 101 of 756; the rest (584, 597, 655) go to the LLM.
- Deviation, on purpose: MUSE's first target is skipped when it equals the English word. en-ar starts with
  identity pairs ("the the"), which would put an English word in an Arabic cell.
- **Blocked:** the key in the HPC `.env` (variable renamed from `LLM_API_KEY` to `NLP_LLM_API_KEY`, value
  untouched, never printed) gets `HTTP 401 Invalid token` from the gateway on `GET /models`. Needs a key
  that works; then run `--limit 20`, read the names, then the full run.
2026-11-26 (Ahmet's Mac, owner's own gateway key in `.env` as `NLP_LLM_API_KEY`, never printed):
- Q04 live smoke passed here (models listed; "ok" in 3.98 s, cached repeat 0.11 s).
- Dry run `--limit 20`: es and ru names fine; one Arabic name came back mixed-script ("السلمander الناري").
  Added to `reply_schema(indices, lang)`: Russian/Arabic names with a Latin letter fail validation, so the
  client's schema repair asks again (repaired: "السلمندر الناري"). New test
  `test_schema_rejects_latin_letters_in_russian_and_arabic_only`; 124 tests pass.
- Full run in progress; the gateway times out now and then (read timeout 55 s) and the script stops. Every
  finished batch is in `cache/llm.sqlite` (local, gitignored), so a rerun of `python -m scripts.build_ft_names`
  resumes and pays only for missing batches. About 0.04 HKD per batch.
- Full run done 15:37. The gateway dropped connections and one batch kept timing out (reasoning used all 2,048
  tokens, the client's doubled-token retry ran past the 55 s read timeout). `config/llm.yaml` timeouts raised:
  read 55 → 120 s, read cap 120 → 240 s, total cap 300 → 900 s. Timeouts are not in the cache key, so earlier
  batches stayed cached; max_tokens unchanged.
- Result: es 755/756, ru 756/756, ar 753/756 named by the LLM. Leak-dropped (ADR-QL05): es [718 pier], ar [453
  bookcase, 454 bookshop, 718 pier] (Arabic مكتبة is the test word for library). MUSE cross-check identical:
  es 111/172, ru 90/159, ar 24/101. No Latin letter in any ru/ar cell. Spend 7.47 HKD (cap 50).
- Verification passed: 124 tests; second run served from cache, `cmp` silent; three count lines as above.
