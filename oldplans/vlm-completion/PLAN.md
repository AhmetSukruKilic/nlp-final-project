# Part V completion — PLAN (Architecture)

Written once. Amend only via a new `DECISIONS.md` ADR-VC entry referenced here.
Codebase orientation: `REFERENCE.md` (read that before touching any task).

## Goal

Part V is built in its minimal version plus V+1, V+3, V+4 and V+5 (`FINDINGS.md` sections 7 to 10). Three
pieces that `SPEC.md` already describes are still missing. When this ledger is done, the report can show:
(1) **route agreement** ("V in full", SPEC Part V): per layer, how far the image of an English word and the
typed word share their similarity structure, with shared 10 nearest neighbours and linear CKA on 500
words of the paper's vocabulary, each against a 1,000-permutation shuffled-label baseline;
(2) **V+2 activation patching** (SPEC V+.): whether the late layers where the routes meet drive the reply,
`vlm_patching.csv`; (3) the **polysemy mini-test** (SPEC "Polysemy mini-test"): for words with two
ImageNet senses, which sense's photos the word lands nearest, `polysemy.csv`.

## The invariant this initiative must not weaken

> Every published Part V, V+1, V+3 and V+4 number stays byte-for-byte reproducible, and every new method
> detail is written into `SPEC.md` before the run that produces its numbers.

This ledger adds new modules and scripts next to the Part V code instead of editing it (ADR-VC01):
`src/vlm.py`, `scripts/run_vlm.py`, `scripts/run_behaviour.py`, `scripts/run_conflict.py` and
`tests/test_vlm.py` are imported, never edited. The shared inputs (`data/paper_class_names.tsv`,
`data/photos/manifest.json`, `N_CONCEPTS`, `SAMPLE_SEED`) are not touched. No model is trained.

## Topology

```
 data/paper_vocabulary.tsv (V02, from the paper's repo) ──► src/paper_vocab.py ──► 500 words
                                                                     │
 src/agreement.py (V03) ◄────────────────────────── scripts/run_agreement.py (V04)
                                                     │  VLM.states: pixels (word image, ".")
                                                     │              text   (blank image, word)
                                                     └► vlm_agreement.csv / .png, embeddings/vlm_agreement_*.npz

 src/patching.py (V05) ◄─────────────────────────── scripts/run_patching.py (V06)
   hook on VLM._lm.layers: replace the last-token     │ pixels(A) with V+3 question ──state at layer L──┐
   state at layer L, read next-token logits           │ photo(B)  with V+3 question ◄─ patched ─────────┘
                                                     └► vlm_patching.csv / .png / _meta.json

 src/polysemy.py (V07) ◄─────────────────────────── scripts/run_polysemy.py (V07)
   centered cosine, sense ranks                        │ sense photos read from the ImageNet val parquet (in memory)
                                                       │ Part I caches core_<model>.npz, Part V cache vlm_*.npz
                                                       └► polysemy.csv

 V01: SPEC.md method details first     V08: FINDINGS.md, results page, SPEC/HANDOVER status last

 Qwen2.5-VL-3B-Instruct, float32 on the Mac (about 15 GB), 37 states = embeddings + 36 LM blocks
```

## Decision table (full ADRs in DECISIONS.md)

| # | Decision | Chosen | Reason |
|---|----------|--------|--------|
| ADR-VC01 | Where the code goes | New `src/agreement.py`, `src/patching.py`, `src/polysemy.py`, `src/paper_vocab.py` and three new scripts; Part V files only imported; one final write-up task | No edit collides with qwen-lora Q02/Q10; published numbers cannot move |
| ADR-VC02 | Source of the 500 words (proposed) | Paper's `lexicon/vocabulary.tsv` at commit `0651a533`, committed as `data/paper_vocabulary.tsv`; 500 drawn with `SEED` from the 1,289 rows outside `brands` and `pseudowords` | The SPEC's "paper's vocabulary" is not in the repo; brands and pseudowords are not English words |
| ADR-VC03 | Agreement method | SPEC wording: shared 10 nearest neighbours and linear CKA per layer, `pixels` vs `text`, English, both read-outs, each set centered, 1,000 row shuffles as baseline | SPEC fixes it; read-outs and centering as in Part V |
| ADR-VC04 | Where agreement numbers go (proposed) | New `vlm_agreement.csv`; `vlm_layers.csv` keeps its 50-concept rows | Different word set and n; editing `run_vlm.py` collides with Q02/Q10 |
| ADR-VC05 | V+2 inputs (proposed) | V+1 pairs (`derangement(50, SEED)`) and V+1 photo (`pick`); V+3 "english" questions in both runs; en, es, ru, zh; layers 0–36; last token | Part V's photo route is a 20-photo mean and its template asks nothing, so no name is predicted |
| ADR-VC06 | V+2 metric (proposed) | margin = best logit of A's first sub-tokens minus B's; `logit_diff` = patched − clean; flip = clean margin < 0 and patched > 0; n = pairs with clean margin < 0 and disjoint token sets; 95% bootstrap over pairs | SPEC names the columns, not the formula |
| ADR-VC07 | V+2 baseline (proposed) | `condition = other`: patch the word-image state of a third concept C ∉ {A, B}, score toward A | Separates "moves to A" from "any patch breaks B" |
| ADR-VC08 | Polysemy words (proposed) | crane (134 bird / 517 machine), tank (847 army tank / 639 tank suit, proxy), pitcher (725 jug / 981 ballplayer, proxy); mouse, bat, nail dropped | Only these have photos of both senses in ImageNet |
| ADR-VC09 | Polysemy scoring (proposed) | Queries: 50 Part I English words + 3 test words; candidates: 50 Part I photo means + 6 sense means; each set centered; DINOv3-H, CLIP-B/16, VLM `pixels` and `text` at layer 36, last token | Same centering and candidates logic as Part I, cached vectors reused |
| ADR-VC10 | Order | V01 writes ADR-VC02 to VC09 into SPEC before any run; V08 is the only task touching FINDINGS and the site | Project rule "fixed before seen" |
| ADR-VC11 | Scope | Whole ledger retired 2026-11-26: Qwen out of scope | Image-only question (crosslang ADR-XL18) |

## Output contract

| file (`results/<user>/core/`) | columns | task |
|---|---|---|
| `vlm_agreement.csv` | `model, readout, layer, lang, n, k, shared_nn, shared_nn_null, shared_nn_p, cka, cka_null, cka_p` | V04 |
| `vlm_agreement.png` | 2 x 2: read-out x (shared NN, CKA), observed and shuffled mean by layer | V04 |
| `vlm_patching.csv` | `layer, lang, n, logit_diff_mean, flip_share` (SPEC) + `model, condition, ci_low, ci_high, n_excluded` | V06 |
| `vlm_patching.png`, `vlm_patching_meta.json` | flip share by layer per language, both conditions; questions, pairs, timing | V06 |
| `polysemy.csv` | `model, word, sense, rank, cosine` (SPEC) + `imagenet_index, n_candidates` | V07 |

Not committed: `results/<user>/embeddings/vlm_agreement_qwen25_vl_3b.npz` (about 600 MB) and any photo.

## Phasing / task clusters (see STATE.md ledger)

0. Method and inputs (V01–V02): SPEC details, the 500 words.
1. Pure code with synthetic tests (V03, V05): agreement, patching. Parallel with each other and with V01, V02.
2. Runs (V04, V06, V07): agreement, patching, polysemy. Each needs V01; parallel with each other.
3. Write-up (V08).

## Out of scope (post-initiative)

- Changing the Part V template, read-outs, the 50-concept sample, or any published number.
- Route agreement in languages other than English, or on the 50 Part I concepts (Backlog).
- Patching any position other than the last token, or any other component (attention heads, MLPs).
- Results-page sections for V+1, V+3, V+4 (they have none today; Backlog).
- E0, A, B, C, D of SPEC Part II.
- Anything in `.ledgers/qwen-lora/` (fine-tuning, adapters, 7-language baselines).
- A second sense for mouse, bat or nail from outside ImageNet.
