# C10 — FINDINGS and results-page section
REPO: this · Depends: C09 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

Answer the owner's question in the project's two public places: a `FINDINGS.md` section and a results-page
panel. The answer is the flow from C09: where along each path the same concept in different languages
stays together, and where it comes apart, with the controls (untrained ViT-B, look-alike split) beside it.

## Before / After

| | Today | After this task |
|---|---|---|
| A reader of `FINDINGS.md` asks "do the generators treat the languages alike?" | Not answered | `### N. Same concept, seven languages: where the outputs agree` with the flow table (clean and Latin groups), one heatmap, reply and label agreement vs chance, limits |
| The results page | No cross-language section | Panel "Same concept, seven languages" with the flow figure and the per-step table |
| The `SPEC.md` section X "Done when" | Not met | Met; this section cites only numbers from the C03-C09 CSVs |

**Unchanged on purpose:** every existing FINDINGS section and results-page panel; the family CSVs.

## Non-negotiables
- Shared files: `FINDINGS.md`, `scripts/build_site.py`, `site/template.html`, `site/index.html` are also
  edited by qwen-lora Q02/Q14, vlm-completion V08, word-vectors W10, zeroshot-layers Z03/Z09. Check none
  is `in_progress`; take the next free `### N.` number at the time of writing.
- Every number in the text comes from a CSV row; name the CSV. No ImageNet photo in the page (decoded
  pictures only, via the contact sheet if shown).
- Say plainly what this does not show: one seed per picture, one prompt, hand translations unreviewed,
  katakana loanwords not caught by the spelling split, mean-of-intervals is not an interval of the mean.
- Run the `verify-findings` skill before calling it done.

## Context (anchors)
- `FINDINGS.md` — results subsections `### 1.` :90 to `### 10.` :339 (more may exist by then);
  "What this does not show" :378.
- `scripts/build_site.py` — section functions `generated` :25, `vlm` :44; `main` :63 builds `data`
  (add `data["crosslang"] = crosslang()` returning `None` when `crosslang_flow.csv` is missing).
- `site/template.html` — panels like `<section class="panel" id="vlmPanel" hidden>` :202; add
  `id="crossPanel"` the same way, shown only when `data.crosslang` is not null.
- `results/<user>/core/crosslang_flow.csv`, `crosslang_flow.png`, the agreement CSVs (C06, C08).

## Files touched
- `FINDINGS.md` — edit (one new section; one line in "What this does not show")
- `scripts/build_site.py` — edit (`crosslang()` and one `data` key)
- `site/template.html` — edit (one panel and its render code)
- `site/index.html` — regenerated

## Steps
- [x] Check the shared-file rule; pick the section number.
- [x] Write the FINDINGS section: question (owner's words), method in four lines pointing to SPEC X,
      the flow table for the clean and Latin groups, reply and label agreement vs chance, controls, limits.
- [x] If `.ledgers/word-vectors/` W07 is done, one sentence comparing the 50-concept es/fr/ru → en rank-1
      (C03, chance 1/50) with `translation.csv` B1 `p_at_1` on 3,000 words (chance 1/7,783), above-chance terms.
- [x] Add `crosslang()` to `build_site.py` and the panel to the template.
- [x] `.venv/bin/python -m scripts.build_site`; open `site/index.html` and read the new panel's text.
- [x] Run the `verify-findings` skill.

## Definition of done
- FINDINGS has the section; the site builds and contains the panel; every number traces to a CSV.
- Other sections and panels byte-for-byte unchanged (check `git diff` of `FINDINGS.md` has only additions
  plus the one "does not show" line).

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_site && grep -c "crossPanel" site/index.html && grep -n "Same concept, seven languages" FINDINGS.md && { git diff -U0 -- FINDINGS.md | grep -c '^-[^-]' || true; }
```

Expected: tests pass; the site path and size; a count of at least 1; the heading line; at most 1 removed line.

## Notes
- 2026-11-26, Ahmet's Mac. Shared-file check: qwen-lora Q02 is `in_progress` (its run is on the DTU HPC; it
  may only regenerate `site/index.html` and touch `build_site.py`/`template.html` "only if" 7 languages break
  them); Q14, V08, W10, Z03, Z09 all `todo`. `FINDINGS.md`, `build_site.py`, `template.html` identical on
  `origin/main` and this branch. Section number: 11 (sections 1–10 existed).
- FINDINGS `### 11.`: question, method, flow table (clean, Latin; mean of row intervals in brackets, stated
  as such), reply/label agreement vs chance, controls (untrained ViT-B, CLIP-B/16, look-alike split for en-fr
  and ja-zh), limits; one line added to "What this does not show"; section 11 commands added to Reproduce.
  `git diff` of FINDINGS: 0 removed lines.
- W07 step skipped: `.ledgers/word-vectors/` W07 is `todo`, no `translation.csv`.
- `build_site.crosslang()` reads `crosslang_flow.csv`/`.png` from `CORE_DIR`, else from the first other
  `results/<user>/core/` that has them (the runs are under `results/k3ngi-b/`, while the rest of the page is
  built from the default user's folder, which holds the Part V files); the page names the folder. A plain
  rebuild with no flag keeps the panel. Site data diff against HEAD: only the `crosslang` key is new. The
  rebuild also picks up Q02's already-committed template colours for fr/ar/ja (3 CSS lines).
- Rounding: half-up on the CSV value in both FINDINGS and the page (JS first used `toFixed`, which printed
  0.145 as 0.14; fixed, and the page gets unrounded values).
- Checked in headless Chrome: panel shows, figure loads, table matches FINDINGS. `node --check` on the
  page script passes.
- verify-findings: PASS after three fixes (both directions given for two look-alike numbers; "about half"
  made explicit as rank-1 0.52 vs replies 0.33; the "near the floor" claim given its intervals). All 46
  numbers in the section traced to `crosslang_flow.csv`, `crosslang_reply_agreement.csv`,
  `crosslang_label_agreement.csv`, `crosslang_*_lookalike.csv`, `crosslang_picture_labels.csv`.
- Verification command passed (81 tests; `crossPanel` count 2; heading at FINDINGS:366; 0 removed lines).
