# Does DINOv3 read the languages written on things? (OCR on nearest photos)

Status: **proposal, needs team agreement.** Not agreed by the team. Nothing below may start before the
team says yes. Source: remote branch `origin/claude/adoring-heisenberg-c7rdwt`, `HANDOVER.md` section
"Proposed idea (2026-11-25, not agreed by the team)" (commits cd9c739, 61b420c; not merged into `main`).
Written: 2026-11-25, from `main` at e30ecd4.

## Goal

Test one possible cause of the Part I result: that DINOv3-H links a written word to the object because
the word was printed on such objects in its training photos (labels, packaging, signs).

## Hypothesis

DINOv3-H learned word–object links from text printed in its training photos, so it reads each language
roughly as often as that language is written on the objects. This would fit the paper's "from images
alone" and read its "word meaning" as co-occurrence. It would also explain the paper's weak synonym
score (6%).

Evidence that motivated it (from the proposal, checked against `main`):

- DINOv3-H hits 15 of 50 Russian words (`results/ahmetsukrukilic/core/ranks.csv`, column
  `dinov3_h_ru_photo` = 1 for accordion, bathtub, bikini, burrito, crib, fly, lemon, leopard, library,
  pineapple, printer, scorpion, sock, volcano, washer). Five look like no English or European form:
  муха (fly), носок (sock), кроватка (crib), ванна (bathtub), стиральная машина (washer).
- Spanish words that do not look like English still hit 0.30, French only 0.09
  (`spelling_split.csv`, rows `dinov3_h,es_photo,does not` = 0.2973 and `dinov3_h,fr_photo,does not` = 0.0857).

## Why not a ledger

A proposal with one cheap first check; whether a larger study follows depends on that check.

## First step: OCR on the nearest photos

For each word DINOv3-H hits, look at the photos it puts nearest the word image and ask whether they
contain written text in that word's language, or the word itself.

What exists:

- `scripts/nearest_photos.py` ranks all 1,000 local photos for each word image and writes contact sheets
  to `results/<user>/core/nearest/<model>_<lang>.png` (committed since PR #7). **The committed
  `nearest_photos.csv` has only `en` and `zh` rows**, and the local `nearest/` folder only
  `dinov3_h_en.png` and `dinov3_h_zh.png`: it was run before the other languages were added. A rerun is
  needed for Russian, Spanish and French.
- `scripts/nn_examples.py` (Uffe) has DINOv3-H examples for every language, but only 3 right and 3 wrong
  words per language plus a few concept rows. Of the five native Russian hits only ванна is in
  `results/uffe0520/core/nn_examples.csv`. Useful for figures, not enough for this test.
- Neither CSV stores which photo is nearest (only its class). OCR needs the photo itself, so a small
  new script must recompute the top-k photo indices from the cached `embeddings/photos_dinov3_h.npz`.

Design, fixed before running:

- Words: the 15 Russian hits, the Spanish "does not look like English" hits, and as a control the
  English hits. Model: `dinov3_h`.
- Photos: the k = 9 nearest photos of each word (same k as `nearest_photos.py`).
- Comparison: for the same class, the share of nearest photos with text in the word's script, against
  the share among that class's other photos (each class has 20). If text drives the match, the nearest
  photos should carry more text than their class-mates.
- Also record whether the OCR output contains the word itself (case-folded, as a substring).
- Hand check every photo flagged with Cyrillic or Arabic text, and a random 20 of the unflagged ones
  (the proposal: Cyrillic and Arabic OCR on photos is unreliable).

## Candidate OCR tools (existence checked 2026-11-25 with `curl -sI`; nothing installed)

| tool | checked | Cyrillic / Latin / Arabic | notes |
|---|---|---|---|
| EasyOCR | PyPI `easyocr` 200, `github.com/JaidedAI/EasyOCR` 200 | ru, en, ar models | scene-text detector, made for photos; first choice. Licence Apache-2.0 (from memory, not read) |
| Tesseract | **installed locally**: `/opt/homebrew/bin/tesseract` 5.5.1, languages `eng osd snum` only; `tessdata_best/rus.traineddata` and `ara.traineddata` 200; Homebrew `tesseract-lang` 200 | needs `rus`, `ara` data added | made for documents, weak on scene text; second opinion. Python wrapper `pytesseract` (PyPI 200) |
| PaddleOCR | PyPI `paddleocr` 200, GitHub 200 | has Cyrillic and Arabic recognition models (from its docs, not verified here) | heavy install (PaddlePaddle); third choice |
| Surya | PyPI `surya-ocr` 200, GitHub 200 | 90+ languages (from its README, not verified here) | code GPL, model weights under a separate restricted licence (from memory; read before use) |
| docTR | PyPI `python-doctr` 200 | Latin first; Cyrillic and Arabic coverage unclear | low priority |
| Apple Vision via `ocrmac` | PyPI `ocrmac` 200; this Mac runs macOS 26.6.2 | Russian supported; Arabic support not checked | no model download; Mac only |

Proposed: EasyOCR with `['ru','en']` and, separately, `['ar','en']` readers, Tesseract with `rus+eng` as
the second opinion. Installing either is a team decision (it adds a dependency to `requirements.txt`).

## Steps (only after team agreement)

- [ ] 0. Team agrees; owner picks the OCR tool. Read the paper's discussion section
      (Gjølbye et al., arXiv:2610.13252; abstract page answers 200) for text-in-photos before claiming
      anything new.
- [ ] 1. Check the Russian interval first: DINOv3-H Russian is 0.30 (0.18–0.42, `metrics.csv` row 8).
      French 0.24 (0.12–0.36). Any per-language "exposure" story rests on these.
- [ ] 2. Rerun nearest photos for all languages and all three models (so the committed CSV is complete,
      not replaced by a one-model file). Check with `git diff` that the existing `en` and `zh` rows are
      unchanged.
- [ ] 3. Write `scripts/ocr_nearest.py`: for the chosen words, top-9 photo indices from the cached
      embeddings, OCR each photo once, write a CSV of text and detected script. No images written next
      to the CSV.
- [ ] 4. Look at `nearest/dinov3_h_ru.png` and `nearest/dinov3_h_es.png` by eye (local only) beside the OCR table.
- [ ] 5. Hand check as in the design. Write the counts into this file and, if the team wants, one
      paragraph in FINDINGS and one slide.

## Commands

```bash
# step 2: existing script, all models, all languages (writes nearest/*.png; committed since PR #7)
.venv/bin/python -m scripts.nearest_photos --models dinov3_h clip_b16 untrained_vitb
git diff --stat results/ahmetsukrukilic/core/nearest_photos.csv
ls results/ahmetsukrukilic/core/nearest/dinov3_h_ru.png
# step 3 (script to be written; name proposed)
.venv/bin/python -m scripts.ocr_nearest --model dinov3_h --langs ru es en --k 9
```

## Outputs

- `results/ahmetsukrukilic/core/nearest_photos.csv` with all 7 languages (committed; text only)
- `results/ahmetsukrukilic/core/nearest/dinov3_h_<lang>.png` (ImageNet photos; committed since PR #7)
- `results/ahmetsukrukilic/core/ocr_nearest.csv`: `model, lang, word, photo_class, photo_file, photo_row,
  is_nearest, ocr_text, script, contains_word, hand_check`. Text read from photos, no pixels. Ask the
  team whether OCR text from ImageNet photos may be committed; if unsure, keep it local.

## What would support or weaken the hypothesis

- **Supports:** the nearest photos of муха, носок and the other native Russian hits carry Cyrillic text
  (packaging, labels) clearly more often than their class-mates, or contain the word itself. Same for
  Spanish non-look-alikes with Latin text. One slide: word image beside the photo with the word on it
  (photo only on the slide if not redistributed; see `presentation-slides.md`).
- **Weakens:** the nearest photos are clean photos of a fly or a sock with no text, at the same rate as
  their class-mates. The co-occurrence story then needs another route (text in other training photos,
  not the ones nearest here).
- **Uninformative:** OCR finds text in almost no photo of any class (photos are 224–256 px crops; small
  text is lost). Then only the hand check says anything.

## Later, if it holds (not part of this plan)

OCR over ImageNet train photos per concept to get a "written exposure" score per word and language, then
logistic regression of hits on it (SPEC Part D1), controlling for word length and spelling similarity.

## Caveats

- DINOv3 was trained on LVD-1689M (private, Instagram), not ImageNet. ImageNet photos are a proxy; the
  result is a correlation, not proof.
- n = 50 concepts, 15 Russian hits, 5 native-looking. Any rate is a few photos.
- The photos are small crops (`data/photos/manifest.json`, source `benjamin-paine/imagenet-1k-256x256`).
  OCR recall on them will be low.
- A nearest photo with text could match because the model reads, or because text-bearing photos look
  alike (packaging, shelves). Class-mate comparison controls for the class, not for this.
- ImageNet photos must not go on redistributed slides. (Committing contact sheets to the private repo is allowed since the owner's PR #7.)

## Dependencies on ledgers

- `.ledgers/word-vectors/`: none for the first step. The "later" regression would belong to Part D1 and
  needs that ledger's E0 vocabulary.
- `.ledgers/qwen-lora/`, `.ledgers/vlm-completion/`, `.ledgers/zeroshot-layers/`: none. This is about the
  Part I image-only model, not the VLM.
