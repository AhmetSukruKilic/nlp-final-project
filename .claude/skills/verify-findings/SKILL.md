---
name: verify-findings
description: Check every number and comparison written into FINDINGS.md, SPEC.md, HANDOVER.md, README.md, site/ or slide text against the CSVs in results/<user>/core/, and check that each claim respects the project's method (centering, word vs photos, chance level, confidence intervals). Use whenever results are written up, a table is copied, or a claim like "X beats Y" is made.
allowed-tools: [Read, Edit, Bash, Grep, Glob]
---

# Verify findings

This project is graded on rigour. A wrong number or an overclaimed comparison costs more than a missing
experiment. Check the write-up against the data, not against memory.

## Steps

1. Find the changed prose: `git diff "$(git merge-base HEAD origin/main)" -- '*.md' site/` (plus any slide text you were given).
   Collect every number and every comparative sentence.
2. **Numbers trace to a file.** For each number, find the row it came from:
   - Part I scores: `results/<user>/core/metrics.csv` (columns `model, pair, variant, top1, ci_low, ci_high, top5, median_rank`),
   - per-word ranks: `ranks.csv`; nearest photos: `nearest_photos.csv`, `nn_examples.csv`,
   - Part V: `vlm_layers.csv`, `vlm_logit_lens.csv`, `vlm_meta.json`.
   Use pandas to look it up (`.venv/bin/python -c "import pandas as pd; ..."`). The number must match
   at the precision shown and come from the `centered` variant unless the text says raw. Mismatch: FAIL.
3. **Comparisons need uncertainty.** For "A is higher than B", look up both 95% intervals. If they
   overlap, the sentence must say they cannot be told apart (50 concepts give wide intervals: about
   plus or minus 0.12). Rewrite the claim, do not drop the numbers.
4. **Method rules** (HANDOVER.md):
   - claims about meaning use word image against **photos**, not against the English word image
     (spelling contaminates it: the untrained model matches 24% of French words to English look-alikes),
   - state chance (1/50 = 0.02 for rank 1) and n,
   - do not compare with the paper's tables (50 candidates here, 1,000 there),
   - an untrained-model baseline or spelling control is cited for any cross-language claim in Latin script.
5. **Citations.** Any paper named must have author, year and a link that was actually opened. Mark
   unopened ones "to verify".
6. Report `findings: PASS` or `FAIL` with a table: claim, source row, verdict, fix.
