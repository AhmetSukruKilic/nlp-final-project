# Slides for the 8-minute presentation, Friday 27 November 2026

Status: **planned, rewritten 2026-11-27 for the image-only scope** (crosslang ADR-XL18, ADR-XL19: no Qwen, no
diffusion). Slides or PDF are submitted before the talk (SPEC "Schedule and priorities"). First written
2026-11-25 from `main` at e30ecd4; the old outline (Part V slides) is in git history.

## Goal

A 10-slide deck, about 48 s per slide, strictly 8 minutes, on one question: how can a model trained on images
only link a written word to its meaning? Part I (word image against photos, 7 languages), the spelling
controls, the cross-language check (FINDINGS section 7), the font check (section 6), and the open "why". One
figure and one number per slide, each traceable to a file and a row.

## Why not a ledger

One deliverable, built from existing figures and CSVs; no code.

## Photo rule

No ImageNet photo on any slide, since the PDF is redistributed. Checked per figure:

| figure | contains photos? | why |
|---|---|---|
| `results/*/core/nearest/*` (incl. `nearest/examples/`) | **yes** | committed since PR #7, but contain ImageNet photos: do not put on slides |
| `words.png` | no | `run_core.py` line 100: tiles of rendered word images only |
| `heatmap_<model>.png` | no | `run_core.py` `plot_heatmaps`: similarity matrices |
| `rendering.png` | no | `run_rendering.py` `plot` |
| `rendering_examples.png` | no | `run_rendering.py` line 147: tiles of rendered word images only |
| `results/k3ngi-b/core/crosslang/heatmap_embedding_dinov3_h_pixels_final.png` | no | `src/crosslang.plot_heatmap`: 7×7 language matrix |

## Slide outline

CSV paths are under `results/ahmetsukrukilic/core/` unless they start with `results/k3ngi-b/`. "Row" = line
number in the file, header is line 1.

| # | title | figure | the one number | source |
|---|---|---|---|---|
| 1 | Can a vision model read? | `words.png` (the 50 words in 7 languages) | 50 concepts × 7 languages, chance 0.02 | `metrics.csv` row 2: `n` = 50, `chance_top1` = 0.0200 |
| 2 | The test: word image against photos | `heatmap_dinov3_h.png` | rank among 50 candidates, hit = rank 1 | `metrics.csv` row 2 (`variant` centered) |
| 3 | An image-only model reads English | `heatmap_dinov3_h.png` English panel, or a 3-bar chart made from the CSV | DINOv3-H 0.70 (95% 0.58–0.82); CLIP 0.90, untrained 0.04 as context | `metrics.csv` row 2 (`dinov3_h,en_photo,centered`); rows 28, 54 |
| 4 | It also reads Spanish and Russian, not Arabic, Japanese, Mandarin | table built from the CSV | Russian: DINOv3-H 15 of 50, CLIP 3 of 50; only this difference survives Holm over 13 comparisons (word against English word, Holm 0.044) | `paired.csv` row 5 (`ru_photo`) and row 11 (`ru_en`) |
| 5 | Spelling leaks into word-against-word, not word-against-photo | small table from the CSV | untrained model: French look-alikes → English word 0.73, → photos 0.00 | `spelling_split.csv` row 24 (`untrained_vitb,fr_en,looks like English`: 0.7333) and row 20 (`…,fr_photo,…`: 0.0000) |
| 6 | Do the translations sit together? | `results/k3ngi-b/core/crosslang/heatmap_embedding_dinov3_h_pixels_final.png` | DINOv3-H English→Spanish 0.50, →Russian 0.30, →Mandarin 0.02 | `results/k3ngi-b/core/crosslang_embeddings.csv` rows 2, 6, 12 |
| 7 | Russian is not spelling | two-bar chart from the CSV | English→Russian: DINOv3-H 0.30 (95% 0.18–0.42), untrained 0.00 | `results/k3ngi-b/core/crosslang_embeddings.csv` rows 6 and 90; context: en-fr non-look-alikes 0.09/0.11 (`crosslang_embeddings_lookalike.csv` row 5) |
| 8 | Not an artefact of the font | `rendering.png`, small strip of `rendering_examples.png` | DINOv3-H English in handwriting 0.68; Mandarin at chance in every font | `rendering.csv` row 8 (`dinov3_h,en,hand,lang`: 0.6800); FINDINGS section 6 table |
| 9 | Why could an image-only model read? | no figure (or the Russian hits as rendered words) | 15 Russian hits, 5 of them look nothing like English (муха, носок, кроватка, ванна, стиральная машина) | `ranks.csv` column `dinov3_h_ru_photo` = 1; hypothesis and test: `.ledgers/plans/ocr-text-in-photos.md` |
| 10 | What this shows and what it does not | no figure | 50 concepts: one word = 2 points, intervals about ±0.12 | FINDINGS "95% intervals"; `metrics.csv` row 2 (`ci_low` 0.58, `ci_high` 0.82) |

Timing: slides 1 and 10 about 30 s each, slides 2 to 9 about 52 s each = 7 min 56 s. Rehearse once with
a timer; if over, merge slides 1 and 2, or slides 6 and 7.

Speaking notes per slide (one sentence each, wording from FINDINGS):

1. Gjølbye et al. (2026) claim image-only models link written words to what they name; we test it in 7 languages.
2. Each word is drawn black on white; we rank the 50 photo averages by centered cosine; guessing gives 2%.
3. DINOv3-H matches 35 of 50 English words, stable across three samples (0.70 to 0.72, `seed_check.csv` rows 2–4); CLIP 45, untrained 2.
4. "DINOv3-H is ahead on Spanish and Russian, CLIP on English; with 50 concepts only the Russian difference survives correction for 13 comparisons." Arabic, Japanese, Mandarin at chance for all three.
5. Against the English word image, similar spellings are similar pictures, so even random weights match look-alikes; against photos they never do, so claims about meaning use photos.
6. Comparing every language with every other, DINOv3-H puts translations together only for English, Spanish, French and Russian; Arabic, Japanese and Mandarin are not grouped with anything.
7. Cyrillic shares no letters with English and random weights match none, yet DINOv3-H links 30% of Russian words to their English translation: that is not letter shape.
8. No font or size changes the story; Mandarin stays at chance in every font.
9. The paper's suggested cause, text printed in training photos (labels, packaging, signs), fits the language pattern but is untested; the next step is OCR on the photos DINOv3-H puts nearest each word.
10. Not language understanding; not the paper's numbers (50 candidates, not 1,000); translations not reviewed; the "why" is a hypothesis.

## Steps

- [ ] 1. Confirm the outline with the team (who presents which part).
- [ ] 2. Run the number check below; every printed value must match the table.
- [ ] 3. Build the deck (owner's tool of choice). Use figures as files, no screenshots of the results page.
- [ ] 4. Build the slide-4, slide-5 tables and the slide-7 chart from the CSVs, not by hand.
- [ ] 5. Go through "Must still be checked"; put any unresolved item on slide 10 as a limit.
- [ ] 6. Export PDF; open it and check every page for photos.
- [ ] 7. Time one run-through; submit before the deadline.

## Commands (number check, read-only)

```bash
cd results/ahmetsukrukilic/core
sed -n '2p;28p;54p' metrics.csv
sed -n '5p;11p' paired.csv
sed -n '20p;24p' spelling_split.csv
sed -n '8p' rendering.csv
sed -n '2,4p' seed_check.csv
cd ../../k3ngi-b/core
sed -n '2p;6p;12p;90p' crosslang_embeddings.csv
sed -n '5p' crosslang_embeddings_lookalike.csv
cd - && .venv/bin/python -c "import pandas as pd; r=pd.read_csv('results/ahmetsukrukilic/core/ranks.csv'); print(int((r.dinov3_h_ru_photo==1).sum()))"
```

Expected last line: `15`.

## Outputs

- The slide deck and its PDF, kept outside `results/` (location to agree with the team; not in git if it
  is a binary the team does not want committed).

## Verification

- The number-check commands print exactly the values in the outline table.
- A page-by-page look at the PDF: no ImageNet photo on any page.
- A timed run-through ends at or before 8:00.

## Must still be checked

- [ ] **Native-speaker review of `data/translations.tsv`.** All six languages were translated by one
      person. Slides 4, 6, 7 rest on them. If not done, say so on slide 10.
- [ ] **Citation.** Cite only Gjølbye et al. (2026, arXiv:2610.13252), and read its abstract page before
      putting the title and authors on slide 1.
- [ ] Sign up for a presentation slot when the sheet is released (HANDOVER).
- [ ] Course overlap: Part I is proposed for the ELEC4542 half (SPEC Part II, "Course overlap"). Confirm with
      the team that this is fine.

## Risks

- 8 minutes is tight for 10 slides. Merge slides 6 and 7 if needed.
- Slide 4: say "ahead on Spanish and Russian" only with the Holm caveat; do not claim Spanish beats CLIP
  after correction (Holm 0.13).
- Slide 9: present the cause as a hypothesis ("fits, not tested"), never as a finding.
- Slides 6 and 7 use `results/k3ngi-b/` (the crosslang run); slides 1–5 and 8 use `results/ahmetsukrukilic/`.
  Same Part I inputs; Kenji's rerun matched `metrics.csv` on all 78 rows (crosslang STATE, Open blockers 3).

## Dependencies on ledgers

- None blocking. All figures and CSVs exist on `main`.
- Out of scope, not used: Qwen and diffusion (`oldplans/`).
