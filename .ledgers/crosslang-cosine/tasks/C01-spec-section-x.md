# C01 — SPEC section X: cross-language agreement of outputs
REPO: this · Depends: — · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

The project rule is "fixed before seen": the method goes into `SPEC.md` before any run. This task copies
ADR-XL02 to ADR-XL06, XL09 and XL10 into a new SPEC section X, plus XL07/XL08 only if the owner has
confirmed them. No code. C03-C08 run only after this is merged into the working branch.

## Before / After

| | Today | After this task |
|---|---|---|
| A teammate asks "how is cross-language agreement measured?" | Not in SPEC; only Part I's lang→English word-image pair and Part V's two zh/en pairs exist | `## X. Cross-language agreement of outputs` names the 21 pairs, the metric, the controls, the three families, every output file and its columns |
| A reviewer checks the comparison was not chosen after the results | Cannot tell | SPEC X has the two paths, their steps, the pair groups and the best-layer rule, dated 2026-MM-DD "before any run" |
| A teammate reads SPEC "Out of scope" | "The diffusion pictures stay an 8-concept illustration." | Unchanged if the owner has not confirmed ADR-XL07; otherwise the line allows section X's inference-only 50 × 7 decode |

**Unchanged on purpose:** every existing SPEC section's text (Part I, Part II A-D, V, V+, Part F if present),
except the one Out-of-scope line and only after the owner's confirmation. No code file.

## Non-negotiables
- Write only decided ADRs. ADR-XL07 and XL08 are **proposed**: ask the owner in this session; if they
  confirm, append an ADR "XL07 confirmed by owner on <date>" (and the same for XL08) to `DECISIONS.md`
  first, then write them into SPEC. If not confirmed, write the picture stage into section X with the
  sentence "Pending the owner's go-ahead (ADR-XL07); not run." and leave the Out-of-scope line as is.
- Do not edit `SPEC.md` while another ledger's SPEC task is `in_progress` (qwen-lora Q01/Q14,
  vlm-completion V01/V08, word-vectors W01/W10, zeroshot-layers Z02/Z07): check their STATE.md rows.
- Keep SPEC's style: plain sentences, "Output:" lines naming files and columns, "Done when:".

## Context (anchors)
- `SPEC.md`
  - Part II status line :97 — add one clause: "X (cross-language agreement of outputs) planned".
  - `## V+. Extensions to V` :316 and the V+3 paragraph — the question `ASK["pixels", "english"]` and the
    `correct_en` rule this section reuses.
  - `## Order and split` :385 — section X goes right before it (after `## F.` if Q01 has added Part F).
  - `## Out of scope` :417; the diffusion line :419; "Comparing hidden states across different models" :422
    (section X compares scores across models, never vectors; say so in one sentence).
- `.ledgers/crosslang-cosine/DECISIONS.md` — ADR-XL02 (metric, column order), XL03 (controls and counts),
  XL04 (Qwen sources, best-layer rule), XL05 (text run), XL06 (picture pipeline), XL09 (file names),
  XL10 (flow).
- `.ledgers/crosslang-cosine/PLAN.md` "The metric" — prose to adapt.

## Files touched
- `SPEC.md` — edit (new section X; status line :97; Out-of-scope line :419 only if XL07 confirmed)
- `.ledgers/crosslang-cosine/DECISIONS.md` — edit (append only if the owner confirms XL07/XL08)

## Steps
- [x] Check no other ledger's SPEC task is `in_progress`.
- [x] Ask the owner once: confirm ADR-XL07 (50 × 7 decode, no ceiling gate) and ADR-XL08 (PNGs not
      committed)? Record the answer; append confirming ADRs if yes.
- [x] Write `## X. Cross-language agreement of outputs`: question (quote the owner's last line), the 7
      languages and 50 concepts, the metric (ADR-XL02 including column order and heatmap layout), controls
      (XL03 with the four look-alike pairs and the threshold), and a "Details fixed <date>, before any run"
      paragraph.
- [x] Three sub-bullets, one per family, each with its inputs, stages, script and output files
      (XL04, XL05, XL06, XL09); the picture family carries XL07's status.
- [x] The comparison (XL10): both paths step by step, groups, statistics, and what the mean of intervals means.
- [x] One "Done when:" line: the three family CSVs, `crosslang_flow.csv/.png`, FINDINGS section.
- [x] Update the Part II status line :97.

## Definition of done
- `SPEC.md` has section X with every decided ADR's content; a stranger could rerun any family from it.
- No existing SPEC sentence changed except the status line and, if confirmed, the diffusion line.

## Verification
```bash
.venv/bin/python -m pytest -q tests && grep -n "^## X\. Cross-language agreement of outputs" SPEC.md && grep -c "crosslang_" SPEC.md && git diff --stat -- SPEC.md && git diff -U0 -- SPEC.md | grep '^-[^-]' || echo "no removed lines"
```

Expected: 51 (or more) tests pass; the heading line; a count of at least 8 file-name mentions; only
`SPEC.md` changed; removed lines are at most the status line :97 and, if XL07 is confirmed, the diffusion line :419.

## Notes
- 2026-11-25, lane B of the parallel run (worktree `crosslang-b`, branch `crosslang-cosine-b`, after
  `git merge crosslang-cosine` at `2c8ef0c`, which brought ADR-XL12 and the run ledger).
- **Shared-file check (2026-11-25):** read-only in this worktree and on `main`: qwen-lora Q01 `todo`
  (`.ledgers/qwen-lora/STATE.md` and `qwen-lora-1-gate/STATE.md`), Q14 `todo` (`qwen-lora/STATE.md`,
  `qwen-lora-4-eval/STATE.md`); vlm-completion V01 `blocked`, V08 `todo`; word-vectors W01 `todo`, W10
  `todo`; zeroshot-layers Z02 `todo`, Z07 `blocked`. No SPEC task `in_progress`. The only `in_progress`
  row in any other ledger is qwen-lora Q02 (seven-language Part V run), which does not touch `SPEC.md`.
  Matches the controller's check of the same day. No Part F in SPEC yet (Q01 not done), so X sits after
  V+ and right before `## Order and split`.
- **Owner question (ADR-XL07, XL08):** asked this session. Kenji (running this ledger) answered on
  2026-11-25: "Not yet / don't know": the owner (Ahmet) has confirmed neither. So: no ADR appended to
  `DECISIONS.md`; the picture stage and labels in SPEC X carry "Pending the owner's go-ahead (ADR-XL07);
  not run."; XL08 is written as "proposed, not confirmed"; the Out-of-scope diffusion line is unchanged.
  C08 stays `blocked`.
- **Sources as they stand after ADR-XL11/XL12:** family 1's Qwen LM rows and vision stages S0-S2 are read
  from C11's `qwen_states_qwen25_vl_3b.npz` (`scripts/run_qwen_states.py`, `src/qwen_states.py`), with
  `{last,mean}__text_{lang}`; not from Part V's npz or Q15. XL04's routes, read-outs and best-layer rule
  are kept. S0/S1/S2 definitions and pooling copied from C11 "Non-negotiables" (patch_embed / ViT before
  merger / merger; 256 patch rows, 64 merged rows).
- **ADR-XL03 counts re-checked** with `src.spelling.spelling_similarity >= 0.5` on the manifest words and
  `load_translations`: en-es 13, en-fr 15, es-fr 20, ja-zh 11, as in the ADR.
- **What SPEC X carries beyond the ADRs, taken from the task files (file formats, not method):** the
  look-alike columns `top1_ab, top1_ba` (C02 frozen API); agreement columns and their definitions (C02,
  PLAN "The metric"); `crosslang_replies.csv` and `crosslang_picture_labels.csv` columns (C06, C08); the
  `crosslang_flow.csv` columns and `drop` (C09); `crosslang/qwen_lm_layers.png` (C04); float64 for
  `prob`/`logprob` and the 98% first-token expectation (C06).
- **Small wording choices (no method change):** ADR-XL02 calls the gap panel "symmetric"; that holds only
  when both sides use the same route (not for `pixels_text`), so SPEC says "symmetric when both sides use
  the same route", as PLAN "The metric" does. ADR-XL10 puts reply/label `same` "in a second panel"; SPEC
  keeps that wording and does not fix the rest of the figure layout.
- **Left for later tasks (not SPEC):** C09's task file still allows dropping S0-S2 "if C05 has not run
  because Q15 failed or was retired". Since ADR-XL11, C05 no longer depends on Q15, and that exception is
  in no ADR, so SPEC X does not carry it. C09's "two panels (text path, picture path)" vs ADR-XL10's
  "second panel" for reply/label: C09 should settle the layout with XL10's wording.
- **Verification (run before the commit, from the worktree root):** 51 passed; heading at line 385;
  22 lines with `crosslang_`; `SPEC.md | 196 +++…-`, 195 insertions, 1 deletion; the one removed line is
  the second physical line of the Part II status sentence (:97-98):
  `-V), E0, A to D and the polysemy mini-test not built yet.`
