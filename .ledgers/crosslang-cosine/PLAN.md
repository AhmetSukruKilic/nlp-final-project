# Cross-language cosine ledger — PLAN (Architecture)

Written once, 2026-11-25. Amend only via a new `DECISIONS.md` ADR-XL entry referenced here.
Codebase orientation: `REFERENCE.md` (read that before touching any task).

## Goal

Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

Take one concept written in 7 languages (the 50 test concepts of `data/translations.tsv`: dog / perro /
chien / собака / كلب / 犬 / 狗). Today nobody can say whether the seven word images end up close to each
other: in the encoders, in what Qwen2.5-VL-3B says, or in what Stable unCLIP draws. After this ledger,
one table per output family and one comparison figure say, for each language pair, how close the
same-concept outputs are, at every step, measured the same way everywhere. The final figure shows where
cross-language agreement appears or disappears along two paths: encoder → text reply, and encoder →
bridge → picture.

## The invariant this initiative must not weaken

> Inference only, scored by one metric, fixed before seen: nothing is trained, no existing result or
> owned file changes, and every method detail is in `SPEC.md` before the run that produces its numbers.

The ridge bridge of `scripts/generate.py` is reused exactly as fitted there (it is not new training).
The ledger never edits `src/vlm.py`, `scripts/run_vlm.py`, `scripts/run_behaviour.py` (Qwen ledger),
`scripts/generate.py` (owner), `scripts/nn_decode.py`, `scripts/nn_decode_figures.py`,
`src/decode_eval.py` (Uffe), or `scripts/run_core.py`. It imports from them. New code goes into new
files with a `crosslang` name.

## Topology

```
data/translations.tsv (50 concepts x 7 languages) -> src.render.render_words -> word images
                                                                                      |
  Family 1 EMBEDDINGS (C03-C05)                                                      |
  core_<model>.npz (Part I, run_core) -------------------------------------------- DINOv3-H, CLIP-B/16, untrained ViT-B
  qwen_states_qwen25_vl_3b.npz (C11, shared with qwen-lora Q15/Q16) ------------- Qwen vision S0-S2 + LM layers 0-36
                                                     \
  Family 2 TEXT GENERATOR (C06)                       \   src/crosslang.py (C02): pair_rows, lookalike_rows,
  VLM.states + VLM.lens + VLM.reply, ASK[pixels,english]   agreement_rows, normalize_reply, plot_heatmap
     -> question-prompt states L0-36, next-token prob / log-prob, greedy reply   (wraps src.vlm.layer_rows
                                                     /     and src.compare)
  Family 3 IMAGE GENERATOR (C07-C08)                /
  core_dinov3_h.npz - language mean -> fit_bridge/to_decoder_space (CLIP ViT-L/14 space, 768)
     -> draw (unCLIP, nn_decode picture cache) -> decoder_embed (re-encode) -> ConvNeXt label among 50
                                                     |
  C09 run_crosslang_compare -> crosslang_flow.csv / .png   ->   C10 FINDINGS + results page
```

All results under `results/<user>/core/` (`src.config.CORE_DIR`), arrays under
`results/<user>/embeddings/` (`EMBEDDINGS_DIR`, gitignored). One big model job at a time on the Mac.

## Decision table (full ADRs in DECISIONS.md)

| # | Decision | Chosen | Reason |
|---|----------|--------|--------|
| D1 | Scope and file ownership (ADR-XL01) | Inference only; new `crosslang` files; import, never edit, owned scripts | Qwen tasks Q02/Q10 edit `src/vlm.py` and the run scripts; owner and Uffe own the decode scripts |
| D2 | The one metric (ADR-XL02) | `layer_rows` per ordered language pair plus centered and raw `cos_same`/`cos_diff`; 21 pairs, 42 ordered rows | Same scorer as Part I and V, so numbers are comparable |
| D3 | Controls (ADR-XL03) | Untrained ViT-B floor; look-alike split by `spelling_similarity >= 0.5` for en-es, en-fr, es-fr and ja-zh; ru/ar/ja/zh vs en are the clean pairs | Separates letter-shape overlap from meaning |
| D4 | Qwen embedding sources and layer choice (ADR-XL04) | Part V npz (routes pixels, text, pixels→text; readouts last, mean; layers 0-36) after Q02; S0-S2 from Q15's npz; heatmaps at layer 36 and the best layer by a fixed rule | Reuse saved states; no new Qwen run for family 1 |
| D5 | Text generator: reuse or regenerate (ADR-XL05) | Regenerate in one run: states, logits via `VLM.lens` on layer 36, greedy replies; cross-check replies against `vlm_behaviour.csv` | Logits are not saved; one run keeps all three outputs on the same inputs and removes the Q02 dependency |
| D6 | Image generator pipeline and picture reuse (ADR-XL06) | Exactly `nn_decode`'s directions, bridge, drawing and PNG cache; pilot JPEGs only as a sanity check | Pictures shared with Uffe's cache; JPEG is lossy and would mix formats |
| D7 | 50 concepts x 7 languages decode vs SPEC "8-concept illustration" (ADR-XL07) | **Confirmed by owner 2026-11-26 (ADR-XL15)**: lift that line for this ledger, inference only, no ceiling gate | SPEC "Out of scope" and `.ledgers/plans/diffusion-full-run.md` currently forbid/defer it |
| D8 | What gets committed (ADR-XL08) | **Confirmed by owner 2026-11-26 (ADR-XL16)**: CSVs, figures, one contact sheet; not the ~400 single PNGs | ~150 MB of PNGs; `results/*/core/generated/` is no longer gitignored |
| D9 | Files and names (ADR-XL09) | One tidy CSV per family, one script per family, heatmaps in `CORE_DIR/crosslang/`, SPEC section "X" | Lets families run in parallel without sharing files |
| D10 | The final comparison (ADR-XL10) | Two fixed paths, fixed steps, three pair groups; mean of ordered-row top1 and gap | Fixed before seen, so the "where does it disappear" story cannot be picked after looking |
| D11 | Who extracts Qwen embeddings (ADR-XL11, supersedes the sources in ADR-XL04) | This ledger, task C11: shared `src/qwen_states.py` + one npz for all 7 languages and stages; qwen-lora Q15/Q16 import it and wait for it | Owner's call; one code path for base and adapters |
| D12 | Second picture path from Qwen's hidden states (ADR-XL17) | C12: ridge bridge from Qwen LM layer 36 (last token) to unCLIP's CLIP-L space, fitted on the same 4,750 untested-class photos; draw/score as C08 into a separate cache | C09 showed the two paths start from different encoders; one vector, two decoders separates encoder from generator |
| D13 | Scope (ADR-XL18) | Image-only: every Qwen task retired (C04–C06, C11–C13); FINDINGS, SPEC, site report only image-only models (C14) | Qwen was trained with text, so it cannot test how an image-only model understands words |
| D14 | Diffusion pictures (ADR-XL19) | Out of scope: C07, C08 retired; reports keep DINOv3-H's own vectors only | Pictures redraw the encoder vector; no test of reading |

## The metric (core mechanic)

For one output (a model, a stage, a layer) we have one array per language, `E[lang]` of shape `(50, D)`
(or `(50, layers, D)`), row i = concept i in every language. For each of the 21 unordered language pairs
(A, B) and each direction:

- `S = similarity(E[A], E[B], centered=True)` (each language's set has its own mean removed, as in Part I).
- `top1`, `ci_low`, `ci_high`, `median_rank`, `gap`, `p`: from `src.vlm.layer_rows(E[A], E[B])` — rank of
  concept i of B among all 50 of B for word i of A; 95% bootstrap over concepts (1,000, seed 0);
  one-sided permutation p for the gap (1,000 shuffles).
- `cos_same` = mean of `diag(S)`, `cos_diff` = mean of off-diagonal `S`; `cos_same - cos_diff == gap`.
  `cos_same_raw`, `cos_diff_raw` the same on `centered=False`.
- Directions A→B and B→A have their own `top1` and `median_rank`; their cosine columns are equal for a
  symmetric output (same route on both sides).

Chance for `top1` is 1/50 = 0.02. Raw cosines are not comparable across spaces; `top1` and centered `gap`
are the numbers the comparison uses. Categorical outputs (greedy reply, ConvNeXt label) get
`agreement_rows`: share of concepts where A and B give the same output, bootstrap interval, the
share expected under shuffled concepts, permutation p, and the share where both are correct.

## Phasing / task clusters (see STATE.md ledger)

0. Method and scorer (C01, C02) — SPEC first (fixed before seen), scoring module with tests.
1. Embeddings (C03 Part I encoders, can start now; C04 Qwen LM layers, after Q02; C05 Qwen vision stages, after Q15).
2. Text generator (C06) — one Qwen run.
3. Image generator (C07 bridge stage, no drawing; C08 pictures, about 75 minutes, owner go-ahead).
4. Comparison and write-up (C09 flow figure; C10 FINDINGS and results page, shared files).

## Out of scope

- Training or fitting anything new (except C12's ridge map, ADR-XL17): no LoRA, no MLP bridge, no decoder adapter (`docs/diffusion-decode.md`
  item 4 needs the owner's go-ahead and is not part of this ledger). The ridge bridge is reused as is.
- Fine-tuned Qwen adapters (Q16 in `.ledgers/qwen-lora-4-eval/` covers those). Base model only.
- New languages, new concepts, other fonts, other prompts than `ASK["pixels", "english"]`.
- Comparing hidden states across different models (SPEC "Out of scope"); the flow compares scores, never vectors.
- More seeds for the decoder; CLIP-B/16 or other models through the bridge (only DINOv3-H has a bridge cache; Qwen allowed for C12 by ADR-XL17).
- Reviewing the hand translations in `data/translations.tsv`.
- Editing any file outside `.ledgers/crosslang-cosine/` except those listed in a task's `## Files touched`.
