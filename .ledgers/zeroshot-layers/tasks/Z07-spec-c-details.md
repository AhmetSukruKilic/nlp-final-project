# Z07 — Fix C's open method details in SPEC
REPO: this · Depends: — (owner confirms ADR-ZL04 to ADR-ZL07) · Status: blocked
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements `SPEC.md` Part II, "C. Classifying photos from a written label" — fills the gaps the section
leaves open, before any C number exists (project rule: fixed before seen).

SPEC C does not say which photos form the centering mean without touching test photos, what the
candidates are when a language covers only some classes, which MUSE target is the label, or how CLIP's
text encoder is run. ADR-ZL04 to ADR-ZL07 propose answers. Once the owner confirms (or a superseding ADR
records a different choice), this task writes the final rules into SPEC C. Z08 may not run before.

## Before / After

| | Today | After this task |
|---|---|---|
| SPEC C "Photos" line | "the 4,750 bridge photos of `scripts/generate.py`" (which contain 750 test photos) | the confirmed centering set (ADR-ZL04 or its successor) and why |
| What "run C on the covered subset" means | undefined | candidates, label centering, the English same-subset rows, ties, never-predicted precision (ADR-ZL05) |
| Which word is the label | undefined | the confirmed MUSE rule (ADR-ZL06) |
| CLIP "the normal way" | prompt only | features, cosine, languages (ADR-ZL07) |
| `zeroshot.csv` columns | SPEC's 13 | SPEC's 13 + `classes, n_classes, chance_top1`; plus `zeroshot_per_class.csv`, `zeroshot_labels.csv` |

**Unchanged on purpose:** every other SPEC section, including D2 and the C metric list itself.

## Non-negotiables
- Start only when STATE.md "Open blockers" records the owner's confirmation (or superseding ADRs exist).
  Then flip this row to `todo`.
- Copy the rules from the ADRs; do not invent new ones. Mark each line with its ADR id.
- This task must land before Z08's run.

## Context (anchors)
- `SPEC.md` — C section (`## C. Classifying photos from a written label`, around line 225–242); "Order and
  split" new-code list (around line 391–398).
- `DECISIONS.md` ADR-ZL04 to ADR-ZL07 (+ any superseding entries); PLAN.md "Metrics (C)" and "Data and
  output contract".
- Conflicts: `SPEC.md` is also edited by qwen-lora Q01, Q14 and possibly word-vectors tasks; by Z02 here.

## Files touched
- `SPEC.md` — edit (C section only)
- `.ledgers/zeroshot-layers/STATE.md` — edit (remove the "Confirm proposed ADRs" blocker)

## Steps
- [ ] Confirm the owner's answer is recorded (STATE.md or a superseding ADR). If not, stop.
- [ ] Replace the "Photos" centering sentence with the confirmed rule; add the manifest path
      `data/zeroshot/manifest.json` and "pixels read from the parquet, never saved" (ADR-ZL03).
- [ ] Add a "Candidates and centering" bullet (ADR-ZL05), extend "Labels" with the MUSE rule and
      `data/zeroshot/labels.tsv` (ADR-ZL06), extend "Baselines" with the CLIP text details (ADR-ZL07).
- [ ] Extend "Output" with the three extra columns and the two extra CSVs.
- [ ] Add `scripts/build_zeroshot_photos.py`, `scripts/build_zeroshot_labels.py` to the new-code list.

## Definition of done
- SPEC C states every rule Z08 uses, each traceable to an ADR; no "4,750 bridge photos" sentence left
  unless the owner chose it.

## Verification
```bash
.venv/bin/python -m pytest -q tests && sed -n '/^## C\. Classifying/,/^## D\./p' SPEC.md \
  | grep -cE "ADR-ZL0[4-7]|data/zeroshot/manifest.json|data/zeroshot/labels.tsv|chance_top1|a photo of a"
```

Expected: tests pass, then a count of at least 7.

## Notes
