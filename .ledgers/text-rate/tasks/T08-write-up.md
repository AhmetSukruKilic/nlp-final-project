# T08 — Write-up in FINDINGS.md
REPO: this · Depends: T05 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> if we do it with cnn would it be easier and can we still prove our point

One new FINDINGS section reporting what the runs show, positive or null, with every number from the CSVs.
Covers the ResNet-18 supervised grid only: T06 and T07 are retired (ADR-TR17). Whether any of this goes
into the paper (Overleaf) is the team's call, not this task's.

## Before / After

| | Today | After this task |
|---|---|---|
| Reader of FINDINGS.md | Sees only the correlational DINOv3-H result | Sees a section "Text pasted into training photos" with the table per rate, the untrained floor, the Russian control, the gate verdict and the limits |
| Claims | none | Each number traceable to `textrate_metrics.csv` / `textrate_gate.csv`; checked by the verify-findings skill |

**Unchanged on purpose:** every other FINDINGS section; `overleaf/`; `site/`; slides.

## Non-negotiables
- Every number copied from a CSV, with its interval. No claim stronger than the gate (ADR-TR11, the main test) allows.
- State the limits: pasted text is never mirrored or cut (ADR-TR05); supervised labels and one architecture only (ADR-TR17);
  10 classes; ImageNet already contains some text (affects all rates equally); `r20-s0` trained in fp32 on
  the Mac, every other run in fp16 on Colab (ADR-TR16, ADR-TR18).
- Use the wording rule from FINDINGS (accuracies as percentages, chance level stated: 10%).
- Run the `verify-findings` skill on the new section before committing.

## Context (anchors)
- `FINDINGS.md` — section numbering and style (tables, short bullets, file paths for sources).
- `results/ahmetsukrukilic/textrate/textrate_metrics.csv`, `textrate_gate.csv`, `textrate_trend.png`.
- `.ledgers/text-rate/tasks/T05-grid-and-gate.md` Notes.

## Files touched
- `FINDINGS.md` — edit (new section at the end)

## Steps
- [ ] Draft the section: question, setup (one paragraph), table (rate × English/Russian/scrambled English × seen/unseen
      font, untrained row, chance), gate verdict, limits (ViT and SimCLR not run, ADR-TR17).
- [ ] Run `verify-findings` on it; fix every mismatch.
- [ ] Commit.

## Definition of done
- New section present; verify-findings reports no mismatch; no other section changed.

## Verification
```bash
git diff --stat -- FINDINGS.md && grep -n "Text pasted into training photos" FINDINGS.md && \
.venv/bin/python -c "import pandas as pd; print(pd.read_csv('results/ahmetsukrukilic/textrate/textrate_gate.csv').tail(1))"
```
Expected: only FINDINGS.md changed; heading found; gate row printed matching what the section says. Then
the verify-findings skill's own check passes.

## Notes
