# C09 — Where agreement appears or disappears (flow)
REPO: this · Depends: C03, C04, C05, C06, C08 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

Put the three families on one axis: along encoder → text reply (Qwen) and encoder → bridge → picture
(DINOv3-H + unCLIP), where does cross-language agreement appear, and where is it lost? Steps, groups and
statistics are fixed by ADR-XL10; this task only assembles the rows the family tasks wrote. C10 writes it up.

## Before / After

| | Today | After this task |
|---|---|---|
| "Do the generators understand the other languages' embeddings?" | Three separate tables | `crosslang_flow.csv`: one row per path × step × pair group with mean top1, mean gap, mean cos_same/cos_diff, mean row interval |
| One picture of the answer | None | `crosslang_flow.png`: two panels (text path, picture path), x = steps, one line per pair group, chance and references marked; categorical steps (reply, label) as `same` vs its chance |
| Which step loses the most | Read by eye from heatmaps | `drop` column: change in mean top1 from the previous step |

**Unchanged on purpose:** every family CSV and figure; ADR-XL10's steps, groups and statistics.

## Non-negotiables
- Steps exactly as ADR-XL10. Text path: `S0`, `S1`, `S2` (C05), `LM` best layer and `LM` layer 36
  (C04; route pixels, readout last; best layer by `src.crosslang.best_layer`), `state` layer 36, `prob`
  (C06), reply `same` (C06 agreement). Picture path: `final`/`dino`, `bridge`, `picture` (C07/C08), label
  `same` (C08 agreement). References: `untrained_vitb` and `clip_b16` `final`; `lang_b = photo` rows.
- Groups: all (42 ordered rows / 21 agreement rows), clean (ru, ar, ja, zh with en), Latin (en-es, en-fr, es-fr).
  Columns: `path, step, order, group, n_rows, top1, gap, cos_same, cos_diff, ci_low_mean, ci_high_mean,
  same, chance_same, drop`. `ci_*_mean` is the mean of row intervals, named so in the figure legend.
- If C05 has not run because Q15 failed or was retired, leave the S0-S2 steps out, say so in the figure
  title and Notes; that is the only allowed deviation.
- No new scoring: read the CSVs only.

## Context (anchors)
- `results/<user>/core/crosslang_embeddings.csv`, `crosslang_text.csv`, `crosslang_pictures.csv`,
  `crosslang_reply_agreement.csv`, `crosslang_label_agreement.csv` (C03-C08).
- `src/crosslang.py` — `LANGS`, `CLEAN_PAIRS`, `LOOKALIKE_PAIRS`, `best_layer`.
- `.ledgers/crosslang-cosine/DECISIONS.md` ADR-XL10.

## Files touched
- `scripts/run_crosslang_compare.py` — create (docstring with the command)
- `results/<user>/core/crosslang_flow.csv` — create
- `results/<user>/core/crosslang_flow.png` — create

## Steps
- [x] Write the script: load the five CSVs, select each step's rows, aggregate per group, compute `drop`.
- [x] Draw the figure (dashed chance line at 0.02 for top1; chance_same markers for the categorical steps).
- [x] Run it; open the figure with Read; run the `verify-experiment` skill.
- [x] Notes: for each path and the clean group, the step with the largest drop and the values either side;
      whether the reply/label agreement is above its chance level.

## Definition of done
- `crosslang_flow.csv` has both paths, every step of ADR-XL10, three groups each.
- Each step's value equals a direct mean of the matching family rows (checked for one step per path).

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_crosslang_compare && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
f = pd.read_csv(CORE_DIR / "crosslang_flow.csv")
assert set(f.path) >= {"text", "picture"} and set(f.group) == {"all", "clean", "latin"}
pic = f[f.path == "picture"]
assert {"dino", "bridge", "picture", "label"} <= set(pic.step), set(pic.step)
assert {"prob", "reply"} <= set(f[f.path == "text"].step)
p = pd.read_csv(CORE_DIR / "crosslang_pictures.csv")
direct = p[(p.stage == "bridge") & (p.lang_b != "photo")].top1.mean()
got = f[(f.path == "picture") & (f.step == "bridge") & (f.group == "all")].top1.item()
assert abs(direct - got) < 1e-9, (direct, got)
print(f.pivot_table(index=["path", "order", "step"], columns="group", values="top1").round(2))
EOF
```

Expected: tests pass; a table of mean rank-1 per path, step and group.

## Notes

- 2026-11-25 (Kenji's session, lane C): code done, not run (it waits for C04, C05, C06, C08). ADR-XL14
  overrides this file: every step is required (the S0-S2 deviation above is withdrawn; a missing step exits 1
  naming the step and its task, nothing written), and the figure is the 2 x 2 grid of ADR-XL14.
- Step names in `crosslang_flow.csv`: text `S0, S1, S2, LM_best, LM_L36, state_L36, prob, reply`; picture
  `dino, bridge, picture, label` (`dino` is read from `crosslang_pictures.csv`; with centering it equals the
  DINOv3-H `final` rows, and the script prints the largest difference). Groups `all, clean, latin`. The best
  layer number is printed and shown in the figure's tick label. References are rows with `path = reference`
  (`untrained_vitb_final`, `clip_b16_final` per group; `photo_dino`, `photo_bridge`, `photo_picture`, group
  `all` only, 7 rows each), so every number in the figure is in the CSV. `drop` = top1 minus the previous
  step's top1 (negative = agreement lost), empty for the first step, the reply/label steps and references.
  For reply and label, `ci_low_mean`/`ci_high_mean` are the means of the agreement rows' `ci_low`/`ci_high`.
- Dry run on synthetic family CSVs (real columns, stages and row counts) in `results/crosslang-dryrun/`, then
  deleted: Verification checks passed, a direct mean matched for `bridge` (picture) and `LM_best` clean
  (text), the figure was opened, and removing the S1 rows and the label CSV gave exit 1 with both named.
- 2026-11-26 — C04, C05, C06 rows now exist in `results/k3ngi-b/core/`. `RESULTS_USER=k3ngi-b python -m
  scripts.run_crosslang_compare` exits writing nothing (ADR-XL14) and names only C08's three steps:
  picture, label, photo_picture. Nothing else is missing.
- 2026-11-26, Ahmet's Mac, `RESULTS_USER=k3ngi-b`, after C08 (a8e441b). Run took seconds; Verification
  passed (81 tests; bridge `all` direct mean equals the flow value; `dino` vs DINOv3-H final max diff 0).
  45 rows, best LM layer 35. Rerun gave a byte-identical `crosslang_flow.csv`. Figure opened: 2 x 2 grid,
  all panels filled, legends readable. verify-experiment: PASS.
- Text path (top1, all / clean / latin): S0 0.045/0.030/0.153 → S1 0.110/0.110/0.233 → S2 0.220/0.255/0.380
  → LM_best (L35) 0.355/0.515/0.530 → LM_L36 0.348/0.515/0.527 → state_L36 0.610/0.663/0.707 → prob
  0.444/0.538/0.587. Agreement is built up step by step inside Qwen; clean group's largest drop is into
  `prob` (-0.125, 0.663 → 0.538); the largest gain is S2 → LM_best (+0.260). Reply: same 0.262/0.330/0.380
  vs chance_same 0.005/0.007/0.008 — far above chance.
- Picture path: dino 0.119/0.097/0.383 → bridge 0.117/0.108/0.360 → picture 0.071/0.072/0.227. Clean
  group's largest drop is into `picture` (-0.035, 0.108 → 0.072); the bridge loses almost nothing. Label:
  same 0.069/0.050/0.173 vs chance_same 0.033/0.034/0.034 — above chance for Latin, near chance for clean.
- References (all): untrained ViT-B 0.04, CLIP-B/16 0.10; words vs photo-mean decodes 0.24 (dino), 0.24
  (bridge), 0.15 (picture).
- Contrast for C10: the text path starts at chance for non-Latin scripts and ends well above it (reply
  agreement 47× chance in the clean group); the picture path never builds cross-script agreement (DINOv3-H
  already near chance for clean pairs) and the drawing step loses about a third of what there is.
