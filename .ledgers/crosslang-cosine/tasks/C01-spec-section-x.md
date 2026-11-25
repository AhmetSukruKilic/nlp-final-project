# C01 — SPEC section X: cross-language agreement of outputs
REPO: this · Depends: — · Status: todo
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
- [ ] Check no other ledger's SPEC task is `in_progress`.
- [ ] Ask the owner once: confirm ADR-XL07 (50 × 7 decode, no ceiling gate) and ADR-XL08 (PNGs not
      committed)? Record the answer; append confirming ADRs if yes.
- [ ] Write `## X. Cross-language agreement of outputs`: question (quote the owner's last line), the 7
      languages and 50 concepts, the metric (ADR-XL02 including column order and heatmap layout), controls
      (XL03 with the four look-alike pairs and the threshold), and a "Details fixed <date>, before any run"
      paragraph.
- [ ] Three sub-bullets, one per family, each with its inputs, stages, script and output files
      (XL04, XL05, XL06, XL09); the picture family carries XL07's status.
- [ ] The comparison (XL10): both paths step by step, groups, statistics, and what the mean of intervals means.
- [ ] One "Done when:" line: the three family CSVs, `crosslang_flow.csv/.png`, FINDINGS section.
- [ ] Update the Part II status line :97.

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
