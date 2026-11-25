# C09 — Where agreement appears or disappears (flow)
REPO: this · Depends: C03, C04, C05, C06, C08 · Status: todo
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
- [ ] Write the script: load the five CSVs, select each step's rows, aggregate per group, compute `drop`.
- [ ] Draw the figure (dashed chance line at 0.02 for top1; chance_same markers for the categorical steps).
- [ ] Run it; open the figure with Read; run the `verify-experiment` skill.
- [ ] Notes: for each path and the clean group, the step with the largest drop and the values either side;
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
