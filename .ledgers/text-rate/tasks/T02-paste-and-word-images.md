# T02 — Pasting and word images `src/textrate.py`
REPO: this · Depends: — · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> okay so i mean we can test that assumption by training vit we will check whether it sees dog or not dog then once we see it understands we gonna test it with dog text

> if we do it with cnn would it be easier and can we still prove our point

The experiment's two image makers: `paste_word` puts the class word into a training photo (ADR-TR05), and
`word_images` makes the evaluation word images (ADR-TR06, TR07, TR09). Also the constants every other task
shares, the subset rule, and the Cyrillic transliteration for the look-alike split. T01 owns data download;
T03 calls this module.

## Before / After

| | Today | After this task |
|---|---|---|
| Putting a word into a photo | No code | `paste_word(img, "acorn", rng)` returns the photo with "acorn" in a random training font, size, place and colour, always fully inside the image |
| Choosing which photos get text | No code | `text_subset(labels, rate=20, seed=0)` returns the same boolean mask every time for the same inputs, 20% of each class |
| Evaluation word images | Paper's `render_words` uses one font and size per language | `word_images("en")` returns 120 images (10 words × 4 fonts × 3 sizes) plus a table saying which font, size and word each is |
| Scrambled-English control (ADR-TR14) | No code | `word_images("en_scr")` gives the same 120-image layout with each class word's letters shuffled, no letter in its original place; `SCRAMBLED` is fixed in code |
| Russian look-alike split | `spelling_similarity` gives 0.0 for every Cyrillic word | `spelling_similarity(translit_ru("бикини"), "bikini") == 1.0` |

**Unchanged on purpose:** `src/render.py`, `src/spelling.py`, `src/compare.py` (called, not edited); all
existing tests.

## Non-negotiables
- `paste_word` draws fonts only from `TRAIN_FONTS`. A test asserts NotoSerif and Caveat are never used.
- `word_images` builds every image with `src.render.render_word`; no second renderer.
- `paste_word` never mutates its input array; same `rng` state → same output.
- No downloads in tests; fonts come from `data/fonts/` (present on the Mac; skip with a clear reason if absent).

## Context (anchors)
- `src/render.py` `render_word` :13 — black on white, centered, shrinks to `MAX_TEXT_WIDTH` (200).
- `src/config.py` — `DATA_DIR` :12, `RESULTS_DIR` :29 (add `TEXTRATE_DIR` after :31), `IMG_SIZE` :47.
- `src/concepts.py` `load_translations` :29.
- `src/spelling.py` `spelling_similarity` :24; `scripts/run_core.py` `COGNATE` :39.
- `data/fonts/` — NotoSans-Regular.ttf, NotoSans-Bold.ttf, NotoSerif-Regular.ttf, Caveat.ttf.
- ADR-TR01, TR05, TR06, TR07, TR09 hold every number used here.

## Files touched
- `src/textrate.py` — create
- `src/config.py` — edit (add `TEXTRATE_DIR = RESULTS_DIR / "textrate"` next to `EMBEDDINGS_DIR`)
- `tests/test_textrate.py` — create

## Steps
- [ ] Constants: `CLASSES` (ADR-TR01 list), `CLASS_INDEX` (word → ImageNet index), `TRAIN_FONTS`,
      `TEST_FONTS`, `UNSEEN_FONTS`, `TEST_SIZES = (32, 52, 72)`, `RU_TRANSLIT` (ADR-TR07 table),
      `TEST_LANGS = ("en", "ru", "en_scr")`.
- [ ] `text_subset(labels: np.ndarray, rate: int, seed: int) -> np.ndarray[bool]` per ADR-TR05.
- [ ] `paste_word(img: np.ndarray, word: str, rng: np.random.Generator) -> np.ndarray` per ADR-TR05
      (height in [0.12, 0.30]×size, width ≤ 0.9×size, box with p = 0.5, luminance contrast ≥ 0.4,
      fits fully). Luminance = 0.2126 R + 0.7152 G + 0.0722 B on 0–1 values.
- [ ] `translit_ru(word: str) -> str` (lowercase; unknown characters kept as is).
- [ ] `scramble(word: str, seed: int) -> str` per ADR-TR14; run it once with `SEED` from `src/config.py`
      and write the result into `SCRAMBLED = {word: scrambled}` as a literal dict.
- [ ] `word_images(lang: str) -> tuple[np.ndarray, pd.DataFrame]`: images `(120, 224, 224, 3)` and a table
      `lang, font, font_seen, size, word, label` in order font → size → class, so each consecutive block
      of 10 is one (font, size) set in `CLASSES` order. For `ru` the `word` column holds the Russian word, for `en_scr` the scrambled word.
- [ ] Add `TEXTRATE_DIR` to `src/config.py`.
- [ ] Tests (named): `test_classes_match_manifest_draw` (seed-0 draw over `data/photos/manifest.json` equals `CLASSES`);
      `test_text_subset_rate_per_class` (rate 20 → round(0.2 n) per class; rate 0 → none; rate 100 → all);
      `test_text_subset_deterministic_and_seed_varies`;
      `test_paste_changes_pixels_and_keeps_input` (output differs, input unchanged, shape and dtype kept);
      `test_paste_deterministic`; `test_paste_only_train_fonts` (monkeypatch font loading, 200 draws, only TRAIN_FONTS seen);
      `test_paste_text_inside_image` (changed-pixel bounding box within the image for 200 draws);
      `test_word_images_shape_and_order` (120 rows; block k is one font/size; labels repeat 0–9);
      `test_word_images_ru_words` (Russian words from translations.tsv);
      `test_translit_ru_lookalikes` (бикини → bikini; similarity ≥ 0.5 for бикини, леопард; < 0.5 for замок, сойка);
      `test_scramble_no_letter_in_place` (same multiset of letters, no position equal, differs from every class word);
      `test_scrambled_constant_matches_function` (`SCRAMBLED[w] == scramble(w, SEED)` for all 10);
      `test_word_images_en_scr` (120 rows, `word` column equals `SCRAMBLED` values).

## Definition of done
- All new tests pass and the full suite still passes (89 + new).
- A contact sheet made by hand in the session (not committed) shows readable words on photos; describe it
  in Notes.
- No existing file except `src/config.py` changed, and that only by one added line.

## Verification
```bash
.venv/bin/python -m pytest -q tests/test_textrate.py && .venv/bin/python -m pytest -q tests && git diff --stat -- src/config.py
```
Expected: both runs pass; `src/config.py` shows `1 insertion(+)`.

## Notes
