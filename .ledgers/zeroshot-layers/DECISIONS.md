# Zero-shot classification and layer-by-layer reading — Decisions (append-only ADR log)

Never edit past entries. Supersede with a new dated entry referencing the one it changes. Prefix
`ADR-ZL` to avoid collision with `ADR-QL` (`.ledgers/qwen-lora/`) and `ADR-WV` (`.ledgers/word-vectors/`).
Referenced back into `PLAN.md`.

Status words: **accepted** = follows SPEC or a direct owner instruction; **proposed, confirm with owner** =
SPEC leaves a real gap and the conservative option was picked. Proposed entries are listed in `STATE.md`
"Open blockers"; Z07 writes them into `SPEC.md` once confirmed, or a superseding ADR records the owner's
other choice.

## ADR-ZL01 — 2026-11-25 — D2 gets its own module and script (accepted)

**Context:** SPEC Part II "Order and split" lists `src/why.py` + `scripts/run_why.py` for D (D1 and D2
together), but also splits the work as "A (plus D1)" and "C (plus D2)", one person each. D1 sits with the
word-vectors ledger. Options: (A) both write into `src/why.py`; (B) D2 in its own files.

**Decision:** D2's code lives in `src/layers.py` (pure functions) and `scripts/run_layers.py` (the run),
tests in `tests/test_layers.py`. `src/why.py` and `scripts/run_why.py` are left to D1. Z02 adds one line to
SPEC's D2 paragraph naming the files.

**Why not (A):** two ledgers editing one file can never run in parallel, and D1 needs E0 while D2 does not.

**Consequences:** SPEC's "New code" list gains one entry. Outputs keep SPEC's names (`layers.csv`,
`layers_<model>.png`).

## ADR-ZL02 — 2026-11-25 — `every_block=False` on `Encoder.__call__` (accepted)

**Context:** SPEC: "`src/embed.py` gains an option to return every block's class token". `src/embed.py`
is used by `run_core`, `seed_check`, `nearest_photos`, `run_rendering`, `generate` (all `enc(images)`),
and `src/vlm.py` imports `pick_device`. Options: (A) keyword on `__call__`; (B) new method; (C) a
constructor flag that registers hooks for the encoder's lifetime.

**Decision:** `Encoder.__call__(images, batch_size=BATCH_SIZE, every_block=False)`. With `False` the code
path is today's, untouched. With `True` it returns `(N, L, D)` float32: the class token (token 0) after each
of the L transformer blocks, before any final norm, block order 1..L. timm (DINOv3-H): forward hooks on each
`self._model.blocks[i]`, registered at the start of the call and removed in a `finally`. HF (CLIP vision,
untrained ViT): `hidden_states[1:]` (index 0 is the embedding output and is dropped). The last block equals
`enc(images)` exactly. `pick_device`, `load_encoder`, `_forward`'s default path and the module docstring's
first sentence do not change.

**Why not (C):** hooks alive for every call would cost memory on the default path and change behaviour for
callers that never asked. (B) works too, but SPEC says "option".

**Consequences:** Callers with positional `batch_size` still work. A test pins `every_block=True[:, -1] ==
enc(x)` for the untrained and a tiny timm DINOv3 model.

## ADR-ZL03 — 2026-11-25 — 200-class photos: own manifest, no pixels on disk (accepted)

**Context:** C needs 20 val photos for all 200 paper classes; Part I extracts only the 50 sampled ones.
`scripts/fetch_photos.py` writes `data/photos/` and `data/photos/manifest.json`, and deletes every photo
folder it did not just write (`:45-48`). README "Team rules": the manifest, `N_CONCEPTS` and `SAMPLE_SEED`
are shared inputs. Options: (A) set `N_CONCEPTS = 200` and rerun `fetch_photos`; (B) a separate folder of
PNGs (needs a new `.gitignore` rule, which four qwen-lora tasks also edit); (C) a separate manifest of
parquet rows, pixels read at run time.

**Decision:** (C). `scripts/build_zeroshot_photos.py` writes `data/zeroshot/manifest.json` (rows only,
same selection rule as `fetch_photos`: first 20 rows of each class in file order, center crop 224 of 256).
`scripts/run_zeroshot.py` reads pixels from `.downloads/imagenet_val/` through those rows and embeds them;
only embeddings are cached (`results/<user>/embeddings/`, already gitignored).

**Why not (A):** changes the shared input and every Part I number. **Why not (B):** a new ignore rule and
4,000 PNGs for no gain; a missed ignore rule would commit ImageNet pixels.

**Consequences:** No `.gitignore`, `src/config.py` or `scripts/fetch_photos.py` edit. The parquet files must
be present (`bash scripts/setup.sh` downloads them).

## ADR-ZL04 — 2026-11-25 — Photo centering set excludes all 200 paper classes (proposed, confirm with owner)

**Context:** SPEC C: "Photo vectors are centered with the mean of a separate set of photos (the 4,750
bridge photos of `scripts/generate.py`), so no test photo is used for centering." The bridge set is the
first 5 val photos of every ImageNet class except the 50 Part I concepts (`scripts/generate.py:75`,
`TRAIN_PER_CLASS = 5` :42): 950 x 5 = 4,750. That includes the 150 paper classes outside the Part I sample,
and their first 5 photos are the first 5 of C's 20 test photos: 750 test photos would be in the centering
mean. Options: (A) the literal 4,750 (contradicts SPEC's own reason); (B) same recipe over the 800 classes
outside all 200 paper names, 5 photos each = 4,000; (C) all 1,000 classes but photos 21–25.

**Decision:** (B). Centering photos = first 5 val rows of each of the 800 ImageNet classes not among the
200 paper `imagenet_index` values. Their mean is computed per model and subtracted from every test photo
vector.

**Why not (C):** test classes would still shape the mean; (B) keeps both test photos and test classes out,
which is the conservative reading of "separate".

**Consequences:** 4,000 centering photos, not 4,750; SPEC C's line is amended by Z07. The existing
`bridge_dinov3_h.npz` cache is not reused.

## ADR-ZL05 — 2026-11-25 — Candidate sets, label centering and metric conventions (proposed, confirm with owner)

**Context:** SPEC C says labels exist in es/fr/ru only "where the MUSE en-l dictionary has the name" and
"run C on the covered subset", but not what the candidates are, how labels are centered, or how ties and
never-predicted classes count.

**Decision:**
- For label language X with covered classes K_X: candidates are the |K_X| labels; queries are the 20·|K_X|
  photos of those classes (photo → label), or the |K_X| labels against those photos (label → photo).
  Chance top-1 = 1/|K_X|. English uses all 200 (`classes = all`) and is also scored on each K_X
  (`classes = covered_es` etc.), so every language has a same-classes English row.
- Label vectors are centered on the mean of the candidate labels of that language and class set; photo
  vectors on the centering-set mean (ADR-ZL04), the same for every class set.
- Rank ties count for the correct class (`src.compare.correct_ranks` convention). A class never predicted
  has precision 0 (and F1 0). Macro = unweighted mean over candidate classes.

**Why not "always 200 candidates, missing labels absent":** then chance and difficulty differ by language
and the English row is not comparable.

**Consequences:** `zeroshot.csv` has extra columns `classes, n_classes, chance_top1` after SPEC's.

## ADR-ZL06 — 2026-11-25 — Label word = first MUSE target in file order (proposed, confirm with owner)

**Context:** MUSE gives several targets per English word (e.g. several Spanish words for one English
noun). SPEC C says "no hand translation" but not which target is rendered. Options: (A) first target in
the full `en-{l}.txt`; (B) the target most similar in spelling; (C) render all and take the best.

**Decision:** (A). For each paper `word`, the label in X is the first target listed for it in the full
MUSE `en-{l}.txt` (lowercased, as in the file). If the word is not a source in that file, the class is not
covered in X. One label per class per language. Multi-word targets are kept as they are (rendered as
written). Coverage is reported per language.

**Why not (B):** picks cognates on purpose and inflates Latin-script scores. **Why not (C):** an oracle.

**Consequences:** Some labels will be the wrong sense of a polysemous English word (MUSE lists senses in no
fixed order); the per-class F1 list exposes them. Labels are committed in `data/zeroshot/labels.tsv` so
anyone can audit them.

## ADR-ZL07 — 2026-11-25 — CLIP text-encoder baseline (proposed, confirm with owner)

**Context:** SPEC C: "CLIP-B/16 used the normal way (its text encoder, prompt "a photo of a {name}")".
Open: which features, centering, languages.

**Decision:** `transformers.CLIPModel.from_pretrained("openai/clip-vit-base-patch16")`; image features =
`get_image_features` (projected, as CLIP zero-shot does), text features = `get_text_features` of
`"a photo of a {word}."` with the English `word` of `paper_class_names.tsv`; raw cosine, no centering.
English only (`label_lang = en`), on `classes = all` and on each `covered_<l>` set. `label_kind =
clip_text`, `model = clip_b16`.

**Why not non-English prompts:** CLIP's text encoder was trained on English captions; that would be a
different experiment (Backlog).

**Consequences:** One more model load (same weights repo as `clip_b16`, already in the Hugging Face cache).
The `clip_b16` rendered-label rows use `src/embed.py`'s pre-norm class token as all Part I numbers do, so
the two CLIP rows differ in both input and feature space; the write-up says so.

## ADR-ZL08 — 2026-11-25 — Provisional interface to word-vectors E0 (accepted; to reconcile with word-vectors' E0 contract before Z06 starts)

**Context:** C needs the English → X MUSE dictionary for the 200 class names. Word-vectors' E0 owns the
MUSE download and loader; its contract is being written in parallel and is not visible yet. SPEC E0 names
only the `<l>-en` train/test splits, while SPEC C names the `en-<l>` dictionary.

**Decision:** Z06 needs exactly:
1. `src/vocab.py`: `load_muse(src: str, tgt: str, split: str = "full") -> dict[str, list[str]]` — source
   word → targets in file order, no filtering, whitespace-split lines.
2. Files under `.downloads/muse/`: `{src}-{tgt}.txt` (full), `{src}-{tgt}.0-5000.txt`,
   `{src}-{tgt}.5000-6500.txt`; at least the full `en-es`, `en-fr`, `en-ru`.
Z06 wraps them as `english_to(lang, words) -> dict[str, list[str]]`.

**Why not download MUSE in this ledger:** two copies of one loader drift apart, and E0 is SPEC's shared
foundation.

**Checked 2026-11-25 (end of planning):** word-vectors froze ADR-WV02 / task W02: `src/vocab.py`
`load_muse(src, tgt="en", split="train", root=MUSE_DIR) -> dict[str, list[str]]`, no filtering, files
`.downloads/muse/en-{es,fr,ru}.txt` fetched by `scripts/build_vocab.py --fetch-only`. Our call
`load_muse("en", l, "full")` fits it; only the defaults differ, so always pass all three arguments.

**Consequences:** Before Z06 starts, re-read `.ledgers/word-vectors/` W02 in case its contract moved. If it differs
(other function name, only `<l>-en` splits), append an ADR here that maps Z06 onto it — e.g. inverting
`<l>-en` (target → sources) — and note the coverage cost. Z06 is the only task that touches it.

## ADR-ZL09 — 2026-12-04 — D2 narrowed by M005: two models, word → photos only, Qwen panel, onset table (accepted)

**Context:** `MESSAGES.md` M005 (Uffe, 2026-12-04) asks for D2 before the report deadline (Sun 6 Dec) and
narrows it; where it differs from Z02/Z03, the message wins. Written before any per-block number was seen.

**Decision:**
1. Models `dinov3_h` and `clip_b16` only (no `untrained_vitb`). Pairs `<lang>_photo` for all 7 languages
   only (no `<lang>_en`). `layers.csv` therefore has (32 + 12) x 7 = 308 rows; columns as PLAN's contract.
2. Read-out, scoring and the last-block check against `metrics.csv` (0.005) as Z02.
3. One figure `layers.png` instead of `layers_<model>.png`: three panels, DINOv3-H, CLIP-B/16 and Qwen2.5-VL-3B
   (`results/uffe0520/core/vlm_layers.csv`, `readout == "last"`, `pair == "pixels_photo"`). x = relative
   depth: block / L for the vision models, layer / 36 for Qwen. Lines for en, es, ru, zh (blue, orange,
   green, red = matplotlib C0–C3), shaded 95% interval, dotted chance line at 0.02. Caption: Qwen's layer 0
   comes after its own vision tower; DINOv3-H and CLIP start from raw patches.
4. `layers_onset.csv` (`model, lang, onset_block, onset_rel, block_at_0.5`) for both vision models and
   Qwen, all 7 languages. `onset_block` = first block whose `ci_low` > 0.02 and stays > 0.02 at every later
   block (empty if the last block is not above); NaN `ci_low` counts as not above. `onset_rel` =
   `onset_block / L` (L = 32, 12, 36). `block_at_0.5` = first block with `top1 >= 0.5`, empty if never.
   For Qwen, "block" = its `layer` column (0..36).
5. Z03: a `FINDINGS.md` section with the figure and onset table; the results-page section is optional and
   skipped here.

**Consequences:** Z02's step list for `<lang>_en`, the untrained model and per-model PNGs is not done; it is
in the Backlog if wanted later.
