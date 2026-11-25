# Slides for the 8-minute presentation, Friday 27 November 2026

Status: **planned.** Slides or PDF are submitted before the talk (SPEC "Schedule and priorities").
Written: 2026-11-25, from `main` at e30ecd4. Numbers below are from the committed CSVs on that commit.

## Goal

A 10-slide deck, about 48 s per slide, strictly 8 minutes: Part I (image-only models read written words),
then Part V (inside one vision-language model), then the strongest V+ results (V+1 conflict, V+3
behaviour against representation, V+4 fonts). One figure and one number per slide, each traceable to a
file and a row.

## Why not a ledger

One deliverable, built from existing figures and CSVs; no code.

## Photo rule

No ImageNet photo on any slide, since the PDF is redistributed. Checked per figure:

| figure | contains photos? | why |
|---|---|---|
| `results/*/core/nearest/*` (incl. `vlm_conflict_examples.png`, `nearest/examples/`, `nearest/decode/`) | **yes** | committed since PR #7, but contain ImageNet photos: do not put on slides |
| `words.png` | no | `run_core.py` line 100: tiles of rendered word images only |
| `heatmap_<model>.png` | no | `run_core.py` `plot_heatmaps`: similarity matrices |
| `vlm_layers.png`, `vlm_logit_lens.png` | no | `run_vlm.py`: line plots |
| `vlm_conflict.png` | no | `run_conflict.py` `plot`: line plot (the examples sheet goes to `nearest/`) |
| `vlm_behaviour.png` | no | `run_behaviour.py` `plot`: bar chart |
| `rendering.png` | no | `run_rendering.py` `plot` |
| `rendering_examples.png` | no | `run_rendering.py` line 147: tiles of rendered word images only |
| `generated_dinov3_h_subset.jpg` | no photo, but its `photos` column is decoded from photo embeddings | allowed by `docs/diffusion-decode.md`; not used below (8 hand-picked concepts) |

To show "a word on a photo" (V+1) draw a schematic: a grey box labelled "photo of an accordion" with a
white label box reading "hamper". No real photo.

## Slide outline

All CSV paths are under `results/ahmetsukrukilic/core/`. "Row" = line number in the file, header is line 1.

| # | title | figure | the one number | source |
|---|---|---|---|---|
| 1 | Can a vision model read? | `words.png` (the 50 words in 7 languages) | 50 concepts × 7 languages, chance 0.02 | `metrics.csv` row 2: `n` = 50, `chance_top1` = 0.0200 |
| 2 | The test: word image against photos | `heatmap_dinov3_h.png` | rank among 50 candidates, hit = rank 1 | `metrics.csv` row 2 (`variant` centered) |
| 3 | An image-only model reads English | `heatmap_dinov3_h.png` English panel, or a 3-bar chart made from the CSV | DINOv3-H 0.70 (95% 0.58–0.82); CLIP 0.90, untrained 0.04 as context | `metrics.csv` row 2 (`dinov3_h,en_photo,centered`); rows 28, 54 |
| 4 | It also reads Spanish and Russian, not Arabic, Japanese, Mandarin | table built from the CSV (no figure file has the 7-language row) | Russian: DINOv3-H 15 of 50, CLIP 3 of 50; only this difference survives Holm over 13 comparisons (word against English word, Holm 0.044) | `paired.csv` row 5 (`ru_photo`: `a_only` 15, `b_only` 3, diff 0.24, CI 0.10–0.40, `p_holm` 0.0905) and row 11 (`ru_en`: `p_holm` 0.0444) |
| 5 | One VLM, three routes: where do they meet? | `vlm_layers.png` (with a one-line route sketch: word image / typed word / photo) | English word image → photos 0.90 at layer 34, last token; 0.22 at layer 12 | `vlm_layers.csv` row 184 (`last,pixels_photo,en,34`: 0.9000, CI 0.80–0.98); row 162 (`…,en,12`: 0.2200) |
| 6 | Mandarin works inside the VLM, and stays Mandarin | `vlm_logit_lens.png` | Mandarin word image: the Mandarin token at median rank 4 of 151,936 at layer 34; English token median 7,869 | `vlm_logit_lens.csv`, median of `rank_zh` over rows with `layer` 34, `lang` zh, `route` pixels (command below); image route itself: `vlm_layers.csv` row 297 (`pixels_photo,zh,36`: 0.84) |
| 7 | A word on the wrong photo (V+1) | `vlm_conflict.png` + schematic (no photo) | Mandarin word: 0.52 of photos land on the written concept at layer 34; non-word 0.02 | `vlm_conflict.csv` row 147 (`last,word,zh,34`: `share_written` 0.5200, p 0.001); row 184 (`last,nonword,zh,34`: 0.0200) |
| 8 | It reads every script; meaning is the bottleneck (V+3) | `vlm_behaviour.png` | Mandarin word image: reads it 1.00, gives the English name 0.58, rank-1 hit 0.84; 15 concepts retrieved but not named | `vlm_behaviour_summary.csv` row 12 (`zh,pixels,read`: `correct` 1.0000) and row 11 (`zh,pixels,english`: `correct` 0.5800, `hit_rank1` 0.8400, `only_hit` 15) |
| 9 | Not an artefact of the font (V+4) | `rendering.png`, small strip of `rendering_examples.png` | DINOv3-H English in handwriting 0.68; VLM Mandarin in brush font 0.88 | `rendering.csv` row 8 (`dinov3_h,en,hand,lang`: 0.6800) and row 128 (`qwen25_vl_3b,zh,hand,lang`, layer 35: 0.8800) |
| 10 | What this shows and what it does not | no figure | 50 concepts: one word = 2 points, intervals about ±0.12 | FINDINGS "95% intervals"; `metrics.csv` row 2 (`ci_low` 0.58, `ci_high` 0.82) |

Timing: slides 1 and 10 about 30 s each, slides 2 to 9 about 52 s each = 7 min 56 s. Rehearse once with
a timer; if over, merge slides 1 and 2.

Speaking notes per slide (one sentence each, wording from FINDINGS):

1. Gjølbye et al. (2026) claim image-only models link written words to what they name; we test it in 7 languages.
2. Each word is drawn black on white; we rank the 50 photo averages by centered cosine; guessing gives 2%.
3. DINOv3-H matches 35 of 50 English words, stable across three samples (0.70 to 0.72, `seed_check.csv` rows 2–4); CLIP 45, untrained 2.
4. "DINOv3-H is ahead on Spanish and Russian, CLIP on English; with 50 concepts only the Russian difference survives correction for 13 comparisons." Arabic, Japanese, Mandarin at chance for all three.
5. In Qwen2.5-VL-3B the word image, the typed word and photos meet, but at the last token only from about layer 28.
6. Shown a Mandarin word image, the model reaches for the Mandarin word, not the English one; the lens cannot rule out an English step.
7. At the position that writes the reply, the written word competes with the picture; non-words covering the same area do not.
8. Reading is not the bottleneck; for Spanish and Russian saying and retrieving go together.
9. No font or size changes the story; Mandarin stays at chance in the image-only models in every font.
10. Not language understanding; not the paper's numbers (50 candidates, not 1,000); translations not yet reviewed.

## Steps

- [ ] 1. Confirm the outline with the team (who presents which part).
- [ ] 2. Run the number check below; every printed value must match the table.
- [ ] 3. Build the deck (owner's tool of choice). Use figures as files, no screenshots of the results page
      (the page shows no photos, but check anyway).
- [ ] 4. Build the slide-4 table and, if used, the slide-3 bar chart from the CSVs, not by hand.
- [ ] 5. Draw the V+1 schematic without any real photo.
- [ ] 6. Go through the "Must still be checked" list; put any unresolved item on slide 10 as a limit.
- [ ] 7. Export PDF; open it and check every page for photos.
- [ ] 8. Time one run-through; submit before the deadline.

## Commands (number check, read-only)

```bash
cd results/ahmetsukrukilic/core
sed -n '2p;28p;54p' metrics.csv
sed -n '5p;11p' paired.csv
sed -n '162p;184p;297p' vlm_layers.csv
sed -n '147p;184p' vlm_conflict.csv
sed -n '11p;12p' vlm_behaviour_summary.csv
sed -n '8p;128p' rendering.csv
sed -n '2,4p' seed_check.csv
cd - && .venv/bin/python -c "import pandas as pd; d=pd.read_csv('results/ahmetsukrukilic/core/vlm_logit_lens.csv'); s=d[(d.layer==34)&(d.lang=='zh')&(d.route=='pixels')]; print(s.rank_zh.median(), s.rank_en.median())"
```

Expected last line: `4.0 7869.0`.

## Outputs

- The slide deck and its PDF, kept outside `results/` (location to agree with the team; not in git if it
  is a binary the team does not want committed).

## Verification

- The number-check commands print exactly the values in the outline table.
- `pdfimages -list <deck>.pdf` (poppler, if installed) or a page-by-page look: no ImageNet photo on any page.
- A timed run-through ends at or before 8:00.

## Must still be checked (HANDOVER open items)

- [ ] **Native-speaker review of `data/translations.tsv`.** All six languages were translated by one
      person. Slides 4, 6, 8 rest on them. If not done by Friday, say so on slide 10.
- [ ] **Related papers unverified.** "Verify the papers named in the VLM idea note before citing any of
      them." Cite only Gjølbye et al. (2026, arXiv:2610.13252) unless another is checked. Its abstract page
      answers HTTP 200 (`curl -sI`, 2026-11-25); that confirms the ID exists, not the title or authors.
      Read the page before putting the citation on slide 1.
- [ ] Sign up for a presentation slot when the sheet is released (HANDOVER).
- [ ] Course overlap: the diffusion pictures and Part I are proposed for the ELEC4542 half (SPEC Part II,
      "Course overlap"). The deck uses no diffusion figure; Part I is needed as the setup. Confirm with
      the team that this is fine.
- [ ] Team confirms the priority order (HANDOVER open item); this deck follows SPEC: Part I then V.

## Risks

- 8 minutes is tight for 10 slides. Cut slide 9 (fonts) to one sentence on slide 10 if needed.
- Slide 4 claims: say "ahead on Spanish and Russian" only with the Holm caveat; do not claim Spanish
  beats CLIP after correction (Holm 0.13).
- Slide 6: say "no sign of an English intermediate step with this lens", not "no English step".
- Numbers may change if Part V is rerun. `.ledgers/qwen-lora/` Q02 reruns Part V and V+3 on seven
  languages and must reproduce the en/es/ru/zh numbers; if Q02 lands before Friday, rerun the number check.

## Dependencies on ledgers

- None blocking. All figures and CSVs exist on `main`.
- `.ledgers/qwen-lora/` Q02 (seven-language baselines) can change the CSVs this deck cites; see Risks.
- `.ledgers/vlm-completion/`, `.ledgers/word-vectors/`, `.ledgers/zeroshot-layers/`: report work, not
  needed for the slides.
