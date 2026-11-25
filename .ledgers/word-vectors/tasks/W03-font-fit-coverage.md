# W03 — Fitted font size and the glyph coverage test (E0)
REPO: this · Depends: W02 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: SPEC Part II, E0 "Done when … a test checks that every kept word renders with the
configured font" (SPEC line 179), and the "rendered font size" feature of D1 (SPEC line 248).

Two small things the rest of the ledger needs from the renderer: a function that says which font size a
word ends up at after the shrink-to-fit loop (D1 uses it as a feature, W08), and a test that every word
in `data/vocab/` has a glyph in its language's configured font, so no word is drawn as empty boxes.
Part I's word images must not change by a single byte.

## Before / After

| | Today | After this task |
|---|---|---|
| D1 asks "at what size was `electrodoméstico` drawn?" | Unknown: `render_word` keeps it internal | `fit_font_size("electrodoméstico", FONTS["es"], 52)` returns the size in px |
| A vocabulary word with a character the font lacks | Silently rendered as a box; nobody notices | `pytest` fails, naming the word and the character |
| Part I word images (`render_words`, all 7 languages) | — | Same arrays byte for byte, checked against the pre-change `src/render.py` |

**Unchanged on purpose:** the output of `render_word` and `render_words` for every input; their
signatures; `src/config.py` (`FONTS`, `FONT_SIZE`, `MAX_TEXT_WIDTH`).

## Non-negotiables
- `render_word` must call `fit_font_size` (one shrink loop, not two copies that can drift), and its
  output must stay identical: the verification compares against `src/render.py` from the merge base.
- The coverage test reads `data/vocab/<l>.tsv` and uses `fontTools.ttLib.TTFont(path).getBestCmap()`
  (fontTools is installed with matplotlib); it skips, like `tests/test_render.py` :7, when fonts or the
  vocabulary files are missing.

## Context (anchors)
- `src/render.py` — `render_word` :13; the loop :19-25 (start at `font_size`, measure with
  `draw.textbbox`, stop when width ≤ `MAX_TEXT_WIDTH` or size ≤ 6, else `size -= 2`); drawing :26-28;
  `render_words` :32.
- `tests/test_render.py` — skip marker :7, `_ink_width` :10, long-word test :24-25.
- `src/config.py` — `FONTS` :58, `FONT_SIZE` :62, `MAX_TEXT_WIDTH` :48.
- `data/vocab/{en,es,fr,ru}.tsv` (W02) — column `word`.

## Files touched
- `src/render.py` — edit (add `fit_font_size(text, font_path, font_size) -> int`; `render_word` uses it)
- `tests/test_render.py` — edit (tests for `fit_font_size`)
- `tests/test_vocab_render.py` — create (glyph coverage over `data/vocab/`)

## Steps
- [ ] Add `fit_font_size`: same loop as today, returns the final size; `ValueError` on empty text.
- [ ] Make `render_word` call it and then draw with `ImageFont.truetype(str(font_path), size)`; keep the
      bbox and centering arithmetic exactly as today.
- [ ] Tests in `tests/test_render.py`: a short word keeps the start size (`fit_font_size("ant", …, 52)
      == 52`); `chrysanthemum` gets a smaller even step (`52 - 2k`) and renders at most 200 px wide; the
      size is never below 6; negative case: empty text raises.
- [ ] `tests/test_vocab_render.py`: for each of `en, es, fr, ru`, every character of every `word` is in
      the cmap of `FONTS[lang]`; on failure list the first 10 offending words.
- [ ] Run the verification (it builds the old module from the merge base and compares arrays).

## Definition of done
- `fit_font_size` exists and is tested; the coverage test passes for all four vocabularies.
- Every Part I word image (50 concepts × 7 languages) and the first 300 Spanish vocabulary words render
  byte-identically to the merge-base `src/render.py`.

## Verification
```bash
d=$(mktemp -d) && git show "$(git merge-base HEAD origin/main)":src/render.py > "$d/render_old.py" && .venv/bin/python -m pytest -q tests && .venv/bin/python - "$d/render_old.py" <<'EOF'
import csv, importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("render_old", sys.argv[1]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
from src import render
from src.concepts import load_translations
from src.config import LANG_NAMES
for lang in LANG_NAMES:
    words = list(load_translations(lang).values())
    assert np.array_equal(old.render_words(words, lang), render.render_words(words, lang)), lang
es = [r["word"] for r in csv.DictReader(open("data/vocab/es.tsv", encoding="utf-8"), delimiter="\t")][:300]
assert np.array_equal(old.render_words(es, "es"), render.render_words(es, "es"))
print("rendering unchanged; fit_font_size('chrysanthemum') =", render.fit_font_size("chrysanthemum", render.FONTS["en"], 52))
EOF
```

Expected: tests pass (including `test_vocab_render.py`, not skipped), then `rendering unchanged; …`
with a size below 52.

## Notes
