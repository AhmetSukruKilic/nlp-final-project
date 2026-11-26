# C01 report: SPEC section X (lane B)

Status: DONE_WITH_CONCERNS (the concerns are minor and belong to later tasks; nothing blocks C01)

Worktree: `nlp-final-project.worktrees/crosslang-b`, branch `crosslang-cosine-b`. Ran
`git merge --no-edit crosslang-cosine` first (fast-forward to `2c8ef0c`: ADR-XL12 and the run ledger).

## Commit

- `3f64aba` C01: SPEC section X: cross-language agreement of outputs
  (`SPEC.md` +195 / -1; `.ledgers/crosslang-cosine/tasks/C01-spec-section-x.md` steps ticked, Status
  done, Notes filled). No AI attribution lines. Not pushed, STATE.md not touched.

## What changed in SPEC.md

- New `## X. Cross-language agreement of outputs` (lines 385-577), right before `## Order and split`
  (there is no Part F yet). It holds:
  - the question, with the owner's last line quoted; the 50 manifest concepts, 7 languages in
    `LANG_NAMES` order, 21 unordered pairs and 42 ordered rows;
  - inference only (XL01);
  - the metric (XL02): `layer_rows` with its settings, the four cosine columns, NaN rule, chance, the
    1,000 vs 10,000 permutations note, the column order, column values (XL09), the 7x7 heatmap layout and
    file pattern; agreement scoring for replies and labels;
  - controls (XL03): untrained ViT-B floor, the four look-alike pairs, threshold 0.5, counts 13/15/20/11
    (I recomputed them and they match), clean pairs, the katakana limit;
  - one sentence: "Section X compares scores across models, never vectors (see Out of scope)."
  - "Details fixed 2026-11-25, before any run" paragraph;
  - Family 1 (embeddings): Part I npz, then C11's `qwen_states_qwen25_vl_3b.npz` for LM layers (with
    `{last,mean}__text`, XL11/XL12) and S0/S1/S2 (definitions and pooling from C11 "Non-negotiables");
    routes, read-outs, row counts, best-layer rule (XL04);
  - Family 2 (text generator, XL05): question, states, `lens`, prob/logprob, replies, correctness, the two
    recorded checks, run time;
  - Family 3 (image generator, XL06): dino, bridge, picture, label, photo-reference rows, pilot JPEG check.
    The picture stage carries "Pending the owner's go-ahead (ADR-XL07); not run.", and XL08 is written as
    "proposed, not confirmed";
  - the comparison (XL10): both paths step by step, references, three groups, statistics, what the mean
    of intervals means, `crosslang_flow.csv` columns;
  - new code (XL01) and one "Done when:" line.
- Part II status line (:97-98): appended "; X (cross-language agreement of outputs) planned." This is the
  only removed or changed existing line. The Out-of-scope diffusion line is unchanged. `DECISIONS.md` is
  untouched.

## Checks recorded

- Shared-file check (read-only, this worktree and `main`): Q01 todo, Q14 todo, V01 blocked, V08 todo, W01
  todo, W10 todo, Z02 todo, Z07 blocked. No SPEC task is `in_progress`. The only `in_progress` row in
  another ledger is qwen-lora Q02, which does not edit SPEC. This matches the controller's check.
- Owner question: Kenji answered on 2026-11-25 "Not yet / don't know". Ahmet has not confirmed XL07 or
  XL08, so no ADR was appended. The answer is recorded in the task's Notes.

## Verification (run as written, from the worktree root, before the commit)

```
$ .venv/bin/python -m pytest -q tests && grep -n "^## X\. Cross-language agreement of outputs" SPEC.md && grep -c "crosslang_" SPEC.md && git diff --stat -- SPEC.md && git diff -U0 -- SPEC.md | grep '^-[^-]' || echo "no removed lines"
...................................................                      [100%]
51 passed in 1.51s
385:## X. Cross-language agreement of outputs
22
 SPEC.md | 196 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++-
 1 file changed, 195 insertions(+), 1 deletion(-)
-V), E0, A to D and the polysemy mini-test not built yet.
```

Against the expected result: 51 tests pass; the heading line is there; 22 lines mention `crosslang_`
(at least 8 needed); only `SPEC.md` changed; the one removed line is the status line.

## Concerns (none needs an ADR for C01)

1. ADR-XL02 calls the heatmap's `gap` panel "symmetric". That is only true when both sides use the same
   route, so it fails for `pixels_text`. SPEC says "symmetric when both sides use the same route", which
   is how PLAN "The metric" puts it. This is wording, not a method change.
2. ADR-XL10 vs the C09 task file. XL10 puts the reply/label `same` "in a second panel"; C09 asks for "two
   panels (text path, picture path)". SPEC keeps XL10's wording and does not fix the rest of the figure
   layout. C09 should settle the layout.
3. The C09 task file still allows dropping S0-S2 "if C05 has not run because Q15 failed or was retired".
   Since ADR-XL11, C05 no longer depends on Q15, and that exception is in no ADR, so SPEC X leaves it out.
   The controller may want to update C09 (or add an ADR) before C09 runs.
4. SPEC X also takes some file-format details from the task files, not the ADRs: the look-alike columns
   (`top1_ab`, `top1_ba`, from C02's frozen API), the agreement columns and definitions, the
   replies/labels/flow columns, `qwen_lm_layers.png`, and float64 for prob/logprob. If a later task
   changes these, SPEC X must change with it.
5. The status line stays dated "Status (2026-11-21)" and still calls V+ not built, though V+1/3/4/5 were
   built later. I only added the one clause the task asked for.

## Files

- `SPEC.md` (committed)
- `.ledgers/crosslang-cosine/tasks/C01-spec-section-x.md` (committed)
- `.ledgers/crosslang-cosine/split-run/C01-report.md` (this file, not committed)
