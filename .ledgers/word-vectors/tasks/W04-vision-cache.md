# W04 — Vision embedding cache for the vocabulary (E0)
REPO: this · Depends: W02 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, E0 "Embedding cache" and "Centering" (SPEC lines 169-172).

Renders every vocabulary word as a Part I word image and stores one class-token vector per word for
`dinov3_h`, `clip_b16` and `untrained_vitb`, so B, D1 and A3 run from disk in minutes. Also adds the one
reader every later task uses (`src/wordvec.load_space`), which checks word order and centers on request.
fastText vectors (W05) use the same format and reader.

## Before / After

| | Today | After this task |
|---|---|---|
| "Give me DINOv3-H's vector for every Spanish vocabulary word" | Needs a 40-minute model run inside every analysis script | `load_space("dinov3_h", "es")` returns the 3,000 words and a `(3000, 1280)` float32 array in a second |
| Centering over the language's vocabulary (SPEC line 172) | Each script would do it its own way | `load_space(..., centered=True)` subtracts the mean over that language's whole vocabulary |
| A cache built from an older vocabulary | Would be used silently | `load_space` raises, naming the cache and saying to rerun `scripts.embed_vocab` |
| A second run of the untrained model on the first 64 English words | — | Matches the cache to 1e-4 (`--compare-cache`) |

**Unchanged on purpose:** `src/embed.py`, `src/render.py` (used, not edited), Part I caches
`core_<model>.npz` and the other files in `results/<user>/embeddings/` (new files use the `vocab_`
prefix only).

## Non-negotiables
- Embedding = `load_encoder(model)(images)`, exactly as Part I (`scripts/run_core.py` :124-126); no
  change to rendering, fonts or sizes.
- Render and embed in chunks of 512 words: all 16,783 images at once would be about 2.5 GB of uint8.
- Store uncentered float32 (ADR-WV04). Write each `.npz` only when the model has finished that language
  (write to `<name>.part.npz`, then rename), so an interrupted run leaves no half cache.
- `--limit N` never writes a cache file.

## Context (anchors)
- `src/embed.py` — `load_encoder` :68, `Encoder.__call__` :61 (`(N,224,224,3) uint8` → `(N,D) float32`).
- `src/render.py` — `render_words(words, lang)` :32.
- `src/compare.py` — `center` :8.
- `src/config.py` — `EMBEDDINGS_DIR` :31, `MODELS` :80.
- `scripts/run_core.py` :117-128 — the cache pattern and the word-order check (:119-121) to copy.
- `src/vocab.py` (W02) — `load_vocab(lang)`, `VOCAB_LANGS`.
- Timing: DINOv3-H about 7 images per second (SPEC line 171) → about 40 minutes for 16,783 images;
  CLIP-B/16 and untrained ViT-B a few minutes each.

## Files touched
- `src/wordvec.py` — create (`SPACE_MODELS = (*MODELS, "fasttext")`; `vocab_words(lang) -> list[str]`;
  `cache_path(model, lang) -> Path` = `EMBEDDINGS_DIR / f"vocab_{model}_{lang}.npz"`;
  `save_space(model, lang, words, emb)`; `load_space(model, lang, centered=False) -> tuple[list[str],
  np.ndarray]`: for vision models `words` must equal `vocab_words(lang)`, for `fasttext` it must be an
  in-order subsequence; `centered=True` subtracts the mean over the returned rows)
- `scripts/embed_vocab.py` — create (`--models`, `--langs`, `--limit N`, `--compare-cache`)
- `tests/test_wordvec.py` — create

## Steps
- [ ] `src/wordvec.py` as above; `save_space` casts to float32 and writes atomically.
- [ ] `scripts/embed_vocab.py`: for each model (load once) and language: read `vocab_words`, embed in
      chunks of 512, save. Print images per second and total time. Docstring: command, output, "gitignored".
- [ ] `--limit N --compare-cache`: embed the first N words and exit non-zero if the max absolute
      difference to the cached rows exceeds 1e-4.
- [ ] Tests (monkeypatch `src.wordvec.EMBEDDINGS_DIR` to `tmp_path`; no model): round trip keeps words
      and values, float32; vision cache with a word list that differs from `vocab_words` raises; a
      fasttext cache with words out of vocabulary order raises, an in-order subset loads; `centered=True`
      gives column means of 0.
- [ ] Smoke: `--models untrained_vitb --langs en --limit 64` prints a shape `(64, 768)` and writes nothing.
- [ ] Full run in the background (STATE.md "Environment" has the command); check the log for all 12
      `model × lang` lines.
- [ ] Run the `verify-experiment` skill; check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- 12 caches exist: `vocab_{dinov3_h,clip_b16,untrained_vitb}_{en,es,fr,ru}.npz`, finite, float32, word
  order equal to `data/vocab/<lang>.tsv`.
- The untrained model reproduces its cache (determinism).
- Nothing under `results/*/embeddings/` is committed.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.embed_vocab --models untrained_vitb --langs en --limit 64 --compare-cache && .venv/bin/python - <<'EOF'
import numpy as np
from src.wordvec import load_space, vocab_words
for m, d in (("dinov3_h", 1280), ("clip_b16", 768), ("untrained_vitb", 768)):
    for l in ("en", "es", "fr", "ru"):
        w, E = load_space(m, l)
        assert w == vocab_words(l) and E.shape == (len(w), d) and E.dtype == np.float32 and np.isfinite(E).all(), (m, l)
        print(m, l, E.shape)
EOF
test -z "$(git status --porcelain | grep -E '\.npz$')" && echo "no npz staged or untracked"
```

Expected: tests pass, the compare step exits 0, 12 shape lines (en 7,783 rows; es, fr, ru 3,000), then
`no npz staged or untracked`.

## Notes
