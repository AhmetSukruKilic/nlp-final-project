# Part V completion — Decisions (append-only ADR log)

Never edit past entries. Supersede with a new dated entry referencing the one it changes. Prefix
`ADR-VC` to avoid collision with `ADR-QL` (`.ledgers/qwen-lora/`). Referenced back into `PLAN.md`.

Status words: **accepted** = taken from `SPEC.md` wording or the owner's brief; **proposed, confirm with
owner** = SPEC leaves a gap and the conservative option was picked. A proposed ADR is confirmed by the
owner saying so; record that by appending a short "ADR-VCnn confirmed" entry (or a superseding ADR if the
owner picks otherwise). V01 must not write a proposed ADR into SPEC until it is confirmed.

## ADR-VC01 — 2026-11-25 — New modules and scripts, Part V files untouched, one write-up task (accepted)

**Context:** The three pieces could be added (A) inside `scripts/run_vlm.py` / `src/vlm.py` (where SPEC
puts route agreement: columns `shared_nn, cka` in `vlm_layers.csv`), or (B) as new modules and scripts
that import the Part V code. `.ledgers/qwen-lora/` tasks Q02 and Q10 edit `scripts/run_vlm.py`,
`scripts/run_behaviour.py`, `scripts/run_conflict.py`, `src/vlm.py`, `tests/test_vlm.py`, and Q02/Q14 edit
`scripts/build_site.py`, `site/template.html`.

**Decision:** (B). New files: `src/paper_vocab.py`, `src/agreement.py`, `src/patching.py`,
`src/polysemy.py`, `scripts/run_agreement.py`, `scripts/run_patching.py`, `scripts/run_polysemy.py`, one
test file per module. Part V files are imported, never edited. Imports of private `VLM` members
(`_lm`, `_inputs`, `_captured`) are allowed in `src/patching.py` only. All `FINDINGS.md`, results-page,
`HANDOVER.md` and SPEC status edits happen in one final task (V08).

**Why not (A):** every edit to those files collides with a qwen-lora task, and `run_vlm.py --layers-only`
rewrites `vlm_layers.csv` from the 50-concept cache, which would drop rows from another word set.

**Consequences:** SPEC's "New code" line for Part V is met for `src/agreement.py`; the script name
differs (`scripts/run_agreement.py`), recorded in SPEC by V01. If Q10 renames `VLM._lm`, `_inputs` or
`_captured`, `src/patching.py` must follow.

## ADR-VC02 — 2026-11-25 — The 500 words come from the paper's `lexicon/vocabulary.tsv` (proposed, confirm with owner)

**Context:** SPEC Part V: "Route agreement (below) uses 500 English words from the paper's vocabulary".
No such file is in the repo: `data/paper_class_names.tsv` has the 200 class names only;
`legacy/data/vocab_en.json` is our own 265-word list ("hand-built in the paper's style",
`legacy/CONTEXT.md`); `legacy/CONTEXT.md` :54 says the paper's 1,561-item vocabulary was not reproduced.
The paper's repository (github.com/gjoelbye/vision-word-semantics, MIT, the source of
`paper_class_names.tsv`) has `lexicon/vocabulary.tsv`: 1,561 rows, columns `list, item, item_role, word,
category, spelling_cluster, concreteness`; lists `synonym_one_edit` 450, `common_nouns` 384, `brands`
192, `synonym_antonym` 150, `country_capital` 120, `synonym_negation` 105, `singular_plural` 80,
`pseudowords` 80; `word` is unique, lower case, 3 to 10 letters. Checked 2026-11-25 at commit
`0651a533d6fe5cb19c007ce9fea9afb9822582ca`. Options: (A) all non-brand, non-pseudoword rows (1,289),
uniform draw of 500; (B) stratified draw per list; (C) all 1,561 rows, draw 500.

**Decision:** (A). Download
`https://raw.githubusercontent.com/gjoelbye/vision-word-semantics/0651a533d6fe5cb19c007ce9fea9afb9822582ca/lexicon/vocabulary.tsv`
unchanged to `data/paper_vocabulary.tsv`. The 500 words: rows whose `list` is not `brands` or
`pseudowords`, sorted by `word`, then `np.random.default_rng(SEED).choice(len(pool), 500, replace=False)`,
returned sorted by `word` (same pattern as `src.concepts.sample_concepts`).

**Why not (B):** SPEC says nothing about strata; a uniform draw is the plainest reading. **Why not (C):**
brand names and pseudowords are not "English words"; pseudowords have no meaning to share.

**Consequences:** country names and capitals are in the pool (lower case, as the paper renders them).
The 500 words may include some of the 200 class names; that is fine (different test). If the owner
prefers (B) or (C), supersede before V02 runs.

## ADR-VC03 — 2026-11-25 — Route agreement method (accepted)

**Context:** SPEC Part V: "route agreement between `pixels` and `text`: shared 10 nearest neighbours and
linear CKA, each with a shuffled-label baseline (1,000 permutations)", per layer, "each set centered on
its own mean (as in Part I)".

**Decision:** For each read-out (`last`, `mean`, as `src.vlm.READOUTS`) and each of the 37 layers, with
X = `pixels` states (n=500, D=2048) and Y = `text` states, rows = the same word:
- Center X and Y on their own column means.
- Shared NN: for each word, its 10 nearest other words by cosine in X and in Y (self excluded; ties broken
  by index); score = |overlap| / 10; `shared_nn` = mean over words. Chance is about 10/499 = 0.02.
- Linear CKA (Kornblith et al. 2019, to verify before citing): with Gram matrices K = XXᵀ, L = YYᵀ of the
  centered sets, `cka` = ⟨K, L⟩_F / (‖K‖_F ‖L‖_F).
- Baseline: 1,000 permutations π of Y's rows (`np.random.default_rng(SEED)`), recompute both scores;
  `*_null` = mean over permutations; `*_p` = (1 + #{null ≥ observed − 1e-12}) / (1 + 1000), one-sided.
- A layer where X or Y does not vary across words (layer 0, `last` read-out) gets NaN, as `layer_rows`.
- `model = qwen25_vl_3b`, `lang = en`, `n = 500`, `k = 10`.

**Consequences:** Same inputs as Part V (`FILLER` = "." in the text slot for `pixels`, blank image for
`text`), so the template is unchanged.

## ADR-VC04 — 2026-11-25 — Agreement numbers go to a new `vlm_agreement.csv` (proposed, confirm with owner)

**Context:** SPEC's Part V output line lists `shared_nn, cka` as columns of `vlm_layers.csv`. That file
holds 50-concept rows (n = 50, four languages, retrieval pairs) and is rewritten by
`scripts/run_vlm.py` (`layers_table` :84, `--layers-only` :153). Agreement uses 500 other words, one
language. Options: (A) separate file; (B) extra rows in `vlm_layers.csv` with `pair = pixels_text_agreement`.

**Decision:** (A) `results/<user>/core/vlm_agreement.csv` with the columns in `PLAN.md`'s output contract,
plus `vlm_agreement.png`. V01 updates SPEC's output line to say so before V04 runs.

**Why not (B):** mixes two word sets with different n in one table, and needs an edit to
`scripts/run_vlm.py` that collides with qwen-lora Q02/Q10; `--layers-only` would silently delete the rows.

**Consequences:** `scripts/build_site.py` reads one more CSV in V08.

## ADR-VC05 — 2026-11-25 — V+2 inputs: V+1 pairs and photo, V+3 questions (proposed, confirm with owner)

**Context:** SPEC V+2: "take the last-token hidden state at layer L from the `pixels` run of concept A
and write it into the `photo` run of concept B at the same position and layer. Record whether the
next-token distribution moves from B's name to A's". Gaps: (1) Part V's `photo` route is the mean over 20
photos, not one run; (2) Part V's template asks nothing (`FILLER` "."), so the next token is not a name;
(3) which pairs (A, B); (4) which languages.

**Decision:**
- Pairs: B = concept i, A = concept `written[i]` with `written = src.conflict.derangement(50, SEED)` (the
  V+1 pairs; no concept is paired with itself).
- Photo of B: the V+1/V+3 single photo, `pick = np.random.default_rng(SEED).integers(0, [len(p) for p in
  photos])` (`scripts/run_conflict.py` :118), slot = `ASK["photo", "english"]` from
  `scripts/run_behaviour.py` :35 ("What is shown in this image? Answer with one word.").
- Word image of A: Part I rendering in language X (`render_words`), slot = `ASK["pixels", "english"]`
  (:36, "What is the English word for what is written in this image? Answer with one word.").
- Languages X: en, es, ru, zh (Part V's four). Layers L = 0..36 (37 states as `VLM.states`); "same
  position" = the last template token of each run. L = 0 replaces the input to block 0, L ≥ 1 the
  output of block L.

**Why not the Part V template:** with no question there is no "B's name" to move away from; the logit
difference would measure noise. **Why not the 20-photo mean:** patching needs one forward pass.

**Consequences:** the patched states come from fresh runs with the V+3 questions, not from the saved Part
V cache. At L = 36 the patch feeds the final norm directly, so it measures what A's word-image state
already predicts; it is reported, not dropped.

## ADR-VC06 — 2026-11-25 — V+2 metric (proposed, confirm with owner)

**Context:** SPEC fixes the columns `layer, lang, n, logit_diff_mean, flip_share` and "logit difference
of the first sub-tokens", not the formula or the denominator.

**Decision:** For a pair (A, B), ids(w) = `VLM.first_token_ids(w)` (src/vlm.py :156) of the concept's
English name (the `word` in `data/photos/manifest.json`). margin = max logit over ids(A) − max logit over
ids(B), at the next-token position. clean = margin in the unpatched photo run; patched = margin after the
patch. Per (condition, lang, layer):
- Pairs used: ids(A) ∩ ids(B) empty and clean margin < 0 (the photo run prefers B over A). `n` = their
  count, `n_excluded` = 50 − n.
- `logit_diff_mean` = mean of (patched − clean) over used pairs.
- `flip_share` = share of used pairs with patched margin > 0; `ci_low, ci_high` = 95% percentile bootstrap
  over pairs (`src.compare.bootstrap_ci`, `N_BOOT`, `SEED`).

**Consequences:** `n` is the same for every layer of one (condition, lang): the clean run does not depend
on L or on the language of the patch source. If n < 20 for any language the write-up says so.

## ADR-VC07 — 2026-11-25 — V+2 baseline: patch from a third concept (proposed, confirm with owner)

**Context:** SPEC lists no baseline for V+2. A flip toward A could come from any patch disrupting B.

**Decision:** Second condition `other`: patch the same layer with the `pixels` state (same question,
same language) of concept C = `third[i]`, where `third` is a seeded draw (`SEED + 1`) with
third[i] ∉ {i, written[i]}; margins are still scored toward A vs B. Condition `word` is the SPEC test.
Column `condition` added to `vlm_patching.csv`.

**Why not a non-word image:** V+1 non-words exist only for en and zh. **Why not "no patch":** that is the
clean run, already the reference of `logit_diff`.

**Consequences:** doubles the patched forward passes (about 15,000 in total on the Mac, see V06).

## ADR-VC08 — 2026-11-25 — Polysemy words: crane, tank, pitcher (proposed, confirm with owner)

**Context:** SPEC: "Take class names with two ImageNet senses or a clear second sense (mouse, crane, bat,
tank, pitcher, nail)". Checked 2026-11-25 against the class names in the ImageNet val parquet metadata
(`.downloads/imagenet_val/`, 1,001 names):
- crane: two classes, 134 `crane` (bird) and 517 `crane2` (the machine; the parquet copy renames the
  duplicate). The only word with two ImageNet senses.
- tank: 847 `tank, army tank, armored combat vehicle, armoured combat vehicle` (one of the paper's 200) and
  639 `maillot, tank suit` (a swimsuit; second sense only through the compound).
- pitcher: 725 `pitcher, ewer` (one of the 200); the baseball sense has no class of its own, nearest is
  981 `ballplayer, baseball player`.
- mouse: only 673 `mouse, computer mouse`; no rodent class.
- nail: only 677 `nail` (metal); no fingernail class.
- bat: no class for either sense.

**Decision:** Test crane (bird 134, machine 517), tank (army tank 847, tank suit 639) and pitcher (jug 725,
baseball player 981). The second senses of tank and pitcher are marked proxy in SPEC and FINDINGS. Drop
mouse, nail, bat: there are no photos of their second sense.

**Why not photos from outside ImageNet:** a new photo source would need its own licence and screening,
for a three-word illustration.

**Consequences:** a mini-test of 3 words and 6 senses; it is an illustration, never a statistic.

## ADR-VC09 — 2026-11-25 — Polysemy scoring (proposed, confirm with owner)

**Context:** SPEC: "which sense's photos is the word image closest to, in DINOv3-H, CLIP and, if Part V
is built, the VLM routes? Output: `polysemy.csv` (`model, word, sense, rank, cosine`)". It does not say
among which candidates `rank` is taken, nor how vectors are centered.

**Decision:**
- Sense photos: the first 20 validation photos of each sense class in parquet file order, center-cropped
  224 from 256 (as `scripts/fetch_photos.py` :39-66), held in memory only; vector = mean embedding.
- Queries Q: the 50 Part I English word vectors plus the 3 test words (53); candidates C: the 50 Part I
  photo means plus the 6 sense means (56). Each set centered on its own mean; `cosine` = cosine of the
  centered vectors; `rank` = 1 + number of candidates with a higher cosine for that query.
- Models: `dinov3_h`, `clip_b16` (class token, `src.embed.load_encoder`; Part I vectors from
  `results/<user>/embeddings/core_<model>.npz` keys `en`, `photo`); `qwen25_vl_3b_pixels` and
  `qwen25_vl_3b_text` (Part V routes at layer 36, last-token read-out, as V+3's `hit_rank1`; Part I-side
  vectors from `vlm_qwen25_vl_3b.npz` keys `last__pixels_en`, `last__text_en`, `last__photo`).
- Extra columns: `imagenet_index`, `n_candidates` (56).

**Why not rank among the two senses only:** a rank among 2 hides whether either sense is near at all.

**Consequences:** none of the 6 sense classes is among the 50 sampled concepts (checked: crane, tank,
pitcher, tank suit, ballplayer are not in `data/photos/manifest.json`); the script asserts this.

## ADR-VC10 — 2026-11-25 — SPEC first, write-up last (accepted)

**Context:** Project rule (qwen-lora REFERENCE "Fixed before seen", SPEC V+1/V+3/V+4 "Details fixed …
before the run").

**Decision:** V01 writes the confirmed ADR-VC02 to VC09 details into `SPEC.md` (Part V, polysemy, V+2)
before V04, V06 or V07 runs anything. A change found necessary during a smoke test is recorded in SPEC
and as a new ADR before the full run, as V+3 did.

**Consequences:** V04, V06, V07 depend on V01. V08 alone edits `FINDINGS.md` and the results page.

## ADR-VC11 — 2026-11-26 — Whole ledger retired: Qwen is out of scope

**Context:** the team (owner, 2026-11-26) limited the project to models trained on images only; Qwen2.5-VL was
trained with text, so it cannot test the paper's claim. See `.ledgers/crosslang-cosine/DECISIONS.md` ADR-XL18.
No task of this ledger had started.

**Decision:** V01–V08 are `retired`. Nothing to undo.

**Consequences:** SPEC keeps Part V and V+ text as a record with a dated out-of-scope note.

