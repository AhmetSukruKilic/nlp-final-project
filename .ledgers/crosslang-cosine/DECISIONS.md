# Cross-language cosine ledger — Decisions (append-only ADR log)

Never edit past entries. Supersede with a new dated entry referencing the one it changes. Prefix `ADR-XL`
to avoid collision with ADR-QL (qwen-lora), ADR-VC (vlm-completion), ADR-WV (word-vectors) and ADR-ZL
(zeroshot-layers). Referenced back into `PLAN.md`.

Written by a planning agent on 2026-11-25 without interrogating the owner (the owner's brief asked for
conservative decisions). Two entries are marked **proposed, confirm with owner**; they are listed in
`STATE.md` "Open blockers". Every other entry is decided and goes into `SPEC.md` in C01.

## ADR-XL01 — 2026-11-25 — Inference only, new files, owned scripts imported not edited

**Context:** The question is diagnostic ("are same-concept outputs close across languages?"). Several
files it needs belong to others: `src/vlm.py`, `scripts/run_vlm.py`, `scripts/run_behaviour.py` are
edited by Qwen tasks Q02 and Q10; `scripts/generate.py` is the owner's; `scripts/nn_decode.py`,
`scripts/nn_decode_figures.py`, `src/decode_eval.py` are Uffe's. Options: (A) add options to those
scripts; (B) new modules that import their functions.

**Decision:** (B). New code lives only in `src/crosslang.py`, `tests/test_crosslang.py`,
`scripts/run_crosslang_embed.py`, `scripts/run_crosslang_text.py`, `scripts/run_crosslang_pictures.py`,
`scripts/run_crosslang_compare.py`. They import `layer_rows`, `VLM` (`src/vlm.py`), `ASK`
(`scripts/run_behaviour.py`), `bridge_data`, `fit_bridge`, `to_decoder_space`, `load_decoder`,
`decoder_embed`, `contact_sheet` (`scripts/generate.py`), `draw_missing`, `picture_path`,
`label_pictures` (`scripts/nn_decode.py`). Nothing is trained or fitted except calling
`generate.fit_bridge` on the existing bridge cache, which reproduces the same ridge map the owner's and
Uffe's runs use.

**Why not (A):** file collisions with Q02/Q10 and edits to files whose owners did not ask for them.

**Consequences:** if Q02 or Q10 renames `ASK` or changes `VLM.states`/`VLM.reply`/`VLM.lens`, the
crosslang scripts break loudly at import or call; tasks name the symbols so a session can re-anchor.
`bridge_data` downloads models when its cache is missing, so the crosslang scripts check that
`bridge_dinov3_h.npz` exists first and refuse to run otherwise.

## ADR-XL02 — 2026-11-25 — One metric for every output

**Context:** The owner asked for a "cos ledger": cosine of same-meaning words across languages. Raw
cosine alone is not comparable across spaces (Part I learned this: the constant text offset dominates).

**Decision:** For every output and each of the 21 unordered pairs of `("en", "es", "fr", "ru", "ar",
"ja", "zh")` (order as `src.config.LANG_NAMES`), both directions are scored: `src.vlm.layer_rows(E[A],
E[B])` gives `top1, ci_low, ci_high, median_rank, gap, p` (centered, 1,000 bootstrap resamples over
concepts with `SEED = 0`, 1,000 permutations `N_PERM_LAYER`). Added per row: `cos_same`, `cos_diff`
(mean diagonal and mean off-diagonal of `similarity(..., centered=True)`), and `cos_same_raw`,
`cos_diff_raw` (`centered=False`). Arrays of shape `(n, D)` are scored as `(n, 1, D)`. A layer where a
set does not vary across concepts keeps `layer_rows`' NaN scores. Columns of every tidy CSV, in order:
`output, model, route, readout, stage, layer, lang_a, lang_b, n, cos_same, cos_diff, cos_same_raw,
cos_diff_raw, gap, top1, ci_low, ci_high, median_rank, p`. Heatmaps: 7×7, rows = query language A,
columns = candidate language B, two panels: `top1` (A→B, asymmetric) and centered `gap` (symmetric);
diagonal blank.

**Why not raw cosine only:** a language offset shifts all 50×50 cosines; the gap and rank-1 cancel it.
**Why not 10,000 permutations as Part I's `run_core`:** Qwen has 37 layers × 3 routes × 2 read-outs ×
42 rows; 1,000 is what Part V uses. Consequence: `p` of Part I rows differs from `metrics.csv` (floor
1/1001), while `top1`, `ci_*`, `median_rank`, `gap` match exactly (C03 checks this).

**Consequences:** one scorer, `src.crosslang.pair_rows`, used by every family.

## ADR-XL03 — 2026-11-25 — Controls

**Context:** Same-concept words in Latin script often share letters (accordion / acordeón / accordéon);
Japanese and Mandarin often share Han characters. A model can match them by shape alone.

**Decision:** (1) Untrained ViT-B (Part I) is the letter-shape floor: any pair it matches is matched by
form. (2) Look-alike split for pairs in the same script family: en-es, en-fr, es-fr and ja-zh. A concept
is "look-alike" for a pair when `src.spelling.spelling_similarity(word_a, word_b) >= 0.5` (the `COGNATE`
threshold of `scripts/run_core.py`:39; it works on Han and kana too because those characters are
`isalpha`). On 2026-11-25 the counts are en-es 13, en-fr 15, es-fr 20, ja-zh 11 of 50. Per group:
`n`, `top1` in each direction (rank still among all 50), `cos_same` (centered, mean over the group's
diagonal). (3) The clean pairs are ru-en, ar-en, ja-en, zh-en: no shared letters.

**Consequences:** each family writes a `*_lookalike.csv` next to its main CSV. Japanese katakana
loanwords that sound like English (アコーディオン) are not caught by spelling; that is a stated limit.

## ADR-XL04 — 2026-11-25 — Qwen embedding sources and which layers get heatmaps

**Context:** Part V saved Qwen states for en/es/ru/zh only; Q02 (qwen-lora-1-gate) reruns Part V on all 7
languages and rewrites `vlm_qwen25_vl_3b.npz`. Q15 saves vision-stage states in
`vlm_stages_qwen25_vl_3b.npz` but its task file does not fix the key names.

**Decision:** LM rows come from the Part V npz after Q02 is done: keys `{readout}__pixels_{lang}` and
`{readout}__text_{lang}`, readouts `last` and `mean`, layers 0-36, routes `pixels` (word image A vs
word image B), `text` (typed A vs typed B) and `pixels_text` (word image A vs typed B, the
generalisation of Part V's `pixels_zh_text_en`). Vision stages S0, S1, S2 come from Q15's npz, word-image
(`pixels`) arrays only; C05 reads `np.load(...).files`, maps the keys, and records the mapping in its
Notes. Heatmaps for Qwen LM: layer 36 and the "best layer", defined now as the layer with the highest
mean `top1` over the 42 ordered rows of route `pixels`, readout `last`; earliest layer on a tie.

**Consequences:** C04 waits for Q02, C05 for Q15. The image-model part (C03) does not wait.

## ADR-XL05 — 2026-11-25 — Text generator: regenerate replies in one new run

**Context:** "Output of the text generator" has three readings: the next-token distribution at the
answer position, the greedy reply, and the last hidden state that produces it. `vlm_behaviour.csv`
holds replies to `ASK["pixels", "english"]` for en/es/ru/zh (7 after Q02), but no logits or states.
Options: (A) reuse those replies and run only a forward pass for logits; (B) one new run that produces
all three on the same inputs.

**Decision:** (B). `scripts/run_crosslang_text.py` renders the 350 word images, uses the slot
`ASK["pixels", "english"]` for each, calls `VLM.states` once (last-token read-out, 37 layers) and
`VLM.reply(..., max_new_tokens=12)` once per image. Next-token logits = `VLM.lens(states["last"][:, 36])`
(final norm then `lm_head` on the last layer's output, which is what `generate` uses for the first token).
Outputs scored with `pair_rows`: `stage = state` (layers 0-36 of the question prompt), `stage = prob`
(softmax of the logits) and `stage = logprob` (log-softmax), full vocabulary of 151,936. Replies:
`normalize_reply` (lower-case, strip, drop punctuation, drop a leading "a ", "an ", "the "), agreement by
`agreement_rows`, correctness by `src.behaviour.is_correct(reply, names_of(class_name, []))` (English
names only, as `correct_en` in V+3). Two checks, recorded not fixed: the first greedy token equals the
lens argmax (expected for at least 98% of the 350); replies equal `vlm_behaviour.csv` (route `pixels`,
ask `english`) for every language that file has.

**Why not (A):** it would make this family wait for Q02 and pair replies from one run with logits from
another. **Consequences:** about 25 minutes of Qwen on the Mac; must not overlap any other Qwen job.

## ADR-XL06 — 2026-11-25 — Image generator: nn_decode's pipeline and picture cache

**Context:** The decode pipeline exists twice (`generate.py`, `nn_decode.py`), same bridge, decoder, seed
and steps; `generate.py` saves JPEG (quality 90) to `generated/<model>/<cond>/`, `nn_decode.py` saves PNG
to `generated/<model>/nn_decode/<cond>/` and reuses pictures on disk. On 2026-11-25 the owner's Mac holds
only the 40 pilot JPEGs (8 concepts × photo, en, es, ru, zh) and no nn_decode PNGs.

**Decision:** Directions exactly as `nn_decode.main`: word = DINOv3-H word embedding minus the mean of its
language's 50 words; photo = mean photo embedding minus the bridge's photo mean `b["mx"]`. Bridge =
`fit_bridge(**bridge_data("dinov3_h", tested, device, force=False))`. Stage `bridge` = `to_decoder_space`
output (768-d CLIP ViT-L/14 image space, before drawing). Pictures drawn with `nn_decode.draw_missing`
(20 steps, 512 px, `SEED`, empty prompt, noise level 0) into nn_decode's PNG cache, so they are shared
with Uffe's runs in both directions. Stage `picture` = `generate.decoder_embed` of each PNG (the
decoder's own CLIP ViT-L/14 image encoder; its feature extractor resizes 512 px to 224). Labels by
`nn_decode.label_pictures` (ConvNeXt-Tiny, restricted to the 50 tested classes). The photo decodes are
the reference: extra rows with `lang_b = "photo"` (word pictures of A against photo pictures, one
direction) at stages `dino`, `bridge`, `picture`. The 40 pilot JPEGs are not used as data; C08 reports
the cosine between each pilot JPEG's and the matching new PNG's re-encoding as a sanity check (expected
above 0.9).

**Why not reuse the JPEGs:** lossy, different file, and 8 of 50 concepts would come from another format;
saving them would cost 7 minutes. **Consequences:** about 400 pictures (7 × 50 + 50) at about 11 s each.

## ADR-XL07 — 2026-11-25 — Decode all 50 concepts in 7 languages (proposed, confirm with owner)

**Context:** `SPEC.md` "Out of scope" says "The diffusion pictures stay an 8-concept illustration."
`.ledgers/plans/diffusion-full-run.md` defers a 50-concept × 4-language run until Uffe's ceiling is
known. The owner's brief for this ledger asks for 50 concepts × 7 languages through unCLIP.

**Decision (proposed):** C01 amends the Out-of-scope line to allow exactly this ledger's inference-only
decode (50 concepts × 7 languages + 50 photo means, one seed), and C08 runs it without waiting for the
ceiling condition of the deferred plan: agreement between languages is informative even when the
pictures are poor (all languages collapsing onto the same few pictures is itself a finding, visible in
`cos_diff` and label agreement). The deferred plan's `generate.py` run stays deferred; it is not this.

**Consequences:** until the owner confirms, C01 writes SPEC section X with the picture stage marked
"pending owner go-ahead" and C08 is `blocked`. C07 (no drawing) is not affected.

## ADR-XL08 — 2026-11-25 — What is committed (proposed, confirm with owner)

**Context:** Since PR #6/#7 single generated pictures and contact sheets are committed and
`results/*/core/generated/` is no longer gitignored. C08 writes about 400 PNGs of 512 px (roughly
150 MB).

**Decision (proposed):** Commit the CSVs, the heatmaps and flow figure, and one contact sheet
(`crosslang_pictures_dinov3_h.jpg`, decoded pictures only, no ImageNet photo). Do not stage the single
PNGs under `generated/dinov3_h/nn_decode/`; stage files by name, never `git add -A`. `*.npz` stay in
`EMBEDDINGS_DIR` (gitignored).

**Consequences:** the PNGs show as untracked in `git status` until the owner decides (commit them, or add
an ignore rule in a separate change).

## ADR-XL09 — 2026-11-25 — Files, names, SPEC section

**Decision:** Per family one script and one tidy CSV in `CORE_DIR`: `crosslang_embeddings.csv`
(`output = embedding`), `crosslang_text.csv` (`output = text`), `crosslang_pictures.csv`
(`output = picture`), each with a `*_lookalike.csv`. Categorical outputs: `crosslang_replies.csv` +
`crosslang_reply_agreement.csv`, `crosslang_picture_labels.csv` + `crosslang_label_agreement.csv`.
Heatmaps in `CORE_DIR / "crosslang"` named `heatmap_<output>_<model>_<route>_<stage>[_L<layer>].png`.
Arrays: `EMBEDDINGS_DIR / "crosslang_text_qwen25_vl_3b.npz"`, `crosslang_bridge_dinov3_h.npz`,
`crosslang_pictures_dinov3_h.npz`. Column values: `model` = the repo keys (`dinov3_h`, `clip_b16`,
`untrained_vitb`, `qwen25_vl_3b`); `stage` = `final` (Part I), `S0`/`S1`/`S2`, `LM`, `state`, `prob`,
`logprob`, `dino`, `bridge`, `picture`; `layer` only for `LM` and `state`; `route` = `pixels`, `text`,
`pixels_text`; `readout` = `last`, `mean`, or empty. SPEC gets a new `## X. Cross-language agreement of
outputs` placed before `## Order and split` (after Part F if Q01 has added it).

## ADR-XL10 — 2026-11-25 — The final comparison, fixed before seen

**Context:** "Where does agreement appear or disappear" can be told many ways after seeing the numbers.

**Decision:** Two paths with fixed steps, in this order.
Text path (Qwen): `S0` → `S1` → `S2` → `LM` best layer (ADR-XL04 rule) → `LM` layer 36 (Part V
template) → `state` layer 36 (question prompt) → `prob` → reply (same normalized reply).
Picture path (DINOv3-H): `final`/`dino` → `bridge` → `picture` → ConvNeXt label (same label).
References drawn on the same axes: untrained ViT-B and CLIP-B/16 `final`; the photo-decode rows.
Three pair groups: all 21 pairs (42 ordered rows); clean (ru, ar, ja, zh with en; 8 ordered rows);
Latin (en-es, en-fr, es-fr; 6 ordered rows). Per step and group: mean `top1`, mean centered `gap`,
mean `cos_same` and `cos_diff`, and the mean of the rows' `ci_low`/`ci_high` (labelled as such: it is
not an interval of the mean). Reply and label steps use `same` from the agreement tables, with their
chance level, in a second panel. Route `pixels`, readout `last` wherever a choice exists.

**Consequences:** C09 implements exactly this; anything else is a new ADR before the run.

## ADR-XL11 — 2026-11-25 — This ledger owns the shared Qwen embedding extraction (C11)

**Context:** C04 and C05 waited for qwen-lora Q02 (7-language Part V states) and Q15 (vision stages). The
owner decided the other way round: "maybe kenji can create embeddings then pass it to uffe" / "say uffe
should wait for kenjis". Embedding files are gitignored, so what really passes between the two ledgers is
code plus, optionally, one npz on the team drive.

**Decision:** New task C11 writes `src/qwen_states.py` (`vision_states`, `lm_states`) and
`scripts/run_qwen_states.py`, frozen interface and npz keys as in the C11 task file, and runs it on the
base model for all 7 languages. C04 and C05 read its npz and no longer depend on qwen-lora. qwen-lora Q15
and Q16 import the same module (ADR-QL16 in `.ledgers/qwen-lora/DECISIONS.md`). The npz is handed over via
the team drive with its sha256 in the committed `qwen_states_meta.json`, or regenerated with one command.

**Why not let each ledger extract its own:** base and fine-tuned models must go through one code path
(qwen-lora invariant), and two hook implementations could differ silently.

**Consequences:** C11 is the first task of this ledger and blocks qwen-lora Q15 and Q16. Its interface can
change only with a new ADR here and in qwen-lora. C11 must reproduce Part V's committed numbers.

## ADR-XL12 — 2026-11-25 — C11's npz also stores `mean__text_{lang}`

**Context:** C11's frozen key list has `last__pixels_{lang}`, `mean__pixels_{lang}` and `last__text_{lang}`,
but C04 scores routes `text` and `pixels_text` with both read-outs (`last`, `mean`; 3 routes × 2 read-outs
× 37 layers × 42 = 9,324 rows), which needs `mean__text_{lang}`. Found by the controller before any C11
code or run, while splitting the ledger into parallel lanes.

**Decision:** `scripts/run_qwen_states.py` also writes `mean__text_{lang}` (50, 37, 2048) for the 7
languages. It comes from the same `VLM.states` call that gives `last__text_{lang}` (that call returns both
read-outs), so no extra forward pass and no other key changes. The frozen function interface
(`vision_states`, `lm_states`) is unchanged.

**Consequences:** additive only: every key qwen-lora Q15/Q16 read keeps its name and shape, so no ADR is
needed in `.ledgers/qwen-lora/`. `qwen_states_meta.json` lists the extra key. REFERENCE "Inputs on disk"
updated to `{last,mean}__text_{l}`.

## ADR-XL13 — 2026-11-25 — An empty output never agrees

**Context:** C02's `agreement_rows` compares outputs with `==`, so two replies that are empty after
`normalize_reply` (a reply of only punctuation) count as "the same reply". Found in the controller's review
of C02, before any reply or label exists.

**Decision:** An empty output (`""` or `None`) is no answer: it never agrees, not even with another empty
output, in `same` and in every shuffle behind `chance_same` and `p`. `n` stays the number of concepts (50),
so an empty reply counts as a disagreement. Labels (`label50`, integers) are never empty, so C08 is
unaffected.

**Why:** "Two languages give the same reply" should mean the model named the same thing; agreeing on
nothing would inflate `same` (a false positive is the worse error for this question).

**Consequences:** a small follow-up change to `src/crosslang.py` `agreement_rows` and one test (lane A,
before C03); C06 lists the empty replies it finds in its Notes.

## ADR-XL14 — 2026-11-25 — C09: every step required; figure is 2 × 2

**Context:** Found in C01's review, before any family CSV beyond Part I and the bridge exists, and before
C09 is written. (1) C09's task file allows leaving S0-S2 out "if C05 has not run because Q15 failed or was
retired". Since ADR-XL11, S0-S2 come from C11's npz, the same file as the `LM` rows, so that case cannot
happen without the `LM` steps missing too; the deviation is in no ADR. (2) ADR-XL10 puts the reply and label
steps "in a second panel", while C09's task file asks for "two panels (text path, picture path)".

**Decision:** (1) The deviation is withdrawn. Every step of ADR-XL10 is required; `run_crosslang_compare`
exits 1 naming the missing step and the family task that makes it, and writes nothing. (2) `crosslang_flow.png`
is a 2 × 2 grid: columns = text path, picture path; top row = the vector steps (mean `top1` per pair group,
x = steps in ADR-XL10 order, dashed chance line at 0.02, the references marked), bottom row = the
categorical step of that path (reply, label): `same` per group as points with `chance_same` as a marker
beside each. `ci_low_mean`/`ci_high_mean` are drawn as a band labelled "mean of row intervals" in the
legend. Nothing else in ADR-XL10 changes (steps, groups, statistics, `drop`, columns).

**Consequences:** C09 implements this; SPEC section X's comparison paragraph stays true (a "second panel"
per path). C09 runs only after C04, C05, C06 and C08 have their rows.

## ADR-XL15 — 2026-11-26 — ADR-XL07 confirmed by owner

**Context:** ADR-XL07 was proposed on 2026-11-25 and C08 was blocked on it. On 2026-11-26 the owner
(Ahmet), shown the trade-off (SPEC "8-concept illustration" line vs this ledger's 50 × 7 decode, ~80 min
of unCLIP inference, no training, not gated on Uffe's ceiling), answered "approve both". No picture-stage
number had been seen.

**Decision:** ADR-XL07 holds as written: C08 decodes 50 concepts × 7 languages plus the 50 photo means,
one seed, inference only, without waiting for the ceiling condition of `.ledgers/plans/diffusion-full-run.md`
(whose own `generate.py` run stays deferred). SPEC's Out-of-scope line is amended to allow exactly this
decode.

**Consequences:** C08 is unblocked (`todo`). SPEC section X's picture-stage status changes from "Pending
the owner's go-ahead" to confirmed. Older Notes that call XL07 "proposed" were true when written.

## ADR-XL16 — 2026-11-26 — ADR-XL08 confirmed by owner

**Context:** ADR-XL08 (what C08 commits) was proposed on 2026-11-25. On 2026-11-26 the owner answered
"approve both", after being told the single PNGs are ~400 files, ~150 MB, and would stay untracked.

**Decision:** ADR-XL08 holds as written: commit the CSVs, heatmaps, flow figure and one contact sheet
(`crosslang_pictures_dinov3_h.jpg`); never stage the single PNGs under `generated/dinov3_h/nn_decode/`;
`*.npz` stay gitignored. Whether to commit or ignore those PNGs later is a separate change, not decided here.

**Consequences:** the PNGs show as untracked in `git status` after C08. SPEC section X's "proposed, not
confirmed" wording for XL08 changes to confirmed.

## ADR-XL17 — 2026-11-26 — C12: a second picture path drawn from Qwen's hidden states (amends ADR-XL01 and PLAN "Out of scope")

**Context:** C09 (2026-11-26) measured that the two paths start from different encoders: for the clean pairs
DINOv3-H is at rank-1 0.10 while Qwen's language model is at 0.52 (layers 35 and 36). So "text agrees, pictures
do not" mixes the encoder with the generator. The picture decoder itself works (photo-mean pictures labelled
right 0.78, C08). The owner asked, 2026-11-26: "just like embed -> text can i do embed -> image with current
results", "isnt qwen lm so embed->text", "ok write the C12 ledger task for qwen bridge", and "implement with
subagents and run the process then investigate the result ... you go ahead". PLAN "Out of scope" said "Training
or fitting anything new ... The ridge bridge is reused as is" and "other models through the bridge (only
DINOv3-H has a bridge cache)"; this lifts both for C12 only.

**Decision:**
- Source vector: Qwen2.5-VL-3B LM hidden state, Part V template, read-out `last`, **layer 36** (the vector
  under Qwen's own output head, i.e. the input of embed → text; C04 `LM_L36`). Word direction = the
  word image's state minus its language's mean over the 50 words (as the `dino` directions). Photo ceiling =
  the concept's photo state (`last__photo`, mean over its 20 photos) minus the bridge photo mean `mx`.
- Bridge: the same `generate.fit_bridge` ridge map (lambda on a held-out 10%), fitted from Qwen states of the
  **same 4,750 photos of the 950 untested classes** that `bridge_dinov3_h.npz` holds (`read_photos(untested,
  5)`, same order), to the same CLIP ViT-L/14 targets `y` from that file. Never fitted on word images or the 50
  tested classes. Qwen photo states are extracted once with `src.qwen_states.lm_states` (template filler `.`)
  and cached with layers 35 and 36 only. This ridge map is the only thing fitted; no diffusion, LoRA, MLP or
  adapter training (`docs/diffusion-decode.md` item 4 still needs a separate go-ahead).
- Drawing, re-encoding, labelling and scoring exactly as C08 (`nn_decode.draw_missing`, `decoder_embed`,
  `label_pictures`, `pair_rows`, `agreement_rows`), into a separate cache
  `results/<user>/core/generated/qwen25_vl_3b/nn_decode/<cond>/<word>.png` (C08's cache untouched).
- Output rows (`output = picture`, `model = qwen25_vl_3b`, `route = pixels`, `readout = last`, `layer = 36`),
  stages `LM` (the source vectors; must equal C04's `LM` layer-36 rows), `bridge`, `picture`; plus
  `lang_b = photo` rows. New files only: `crosslang_qwen_pictures.csv`, `_lookalike.csv`,
  `crosslang_qwen_picture_labels.csv`, `crosslang_qwen_label_agreement.csv`, heatmap
  `crosslang/heatmap_picture_qwen25_vl_3b_pixels_picture_L36.png`, contact sheet
  `crosslang_qwen_pictures.jpg`. C07/C08 files and `crosslang_flow.*` unchanged.
- Committed as ADR-XL16: CSVs, heatmap, contact sheet; not the PNGs, not the npz.
- Decided before any C12 number is seen: layer 36, read-out `last`, the groups (all, clean, Latin), the
  comparison against C08 (same stages) and C06 (reply agreement on the same layer's vector).

**Consequences:** PLAN gets row D12; its Out-of-scope lines on fitting and on other models through the bridge
no longer apply to C12. Older Notes and ADR-XL01 text saying "nothing is trained except reusing the ridge
bridge" were true when written. Caveat stated in C12: the map is fitted on photo states and applied to
word-image states (modality gap); the photo ceiling separates a gap failure from a decoder failure.

## ADR-XL18 — 2026-11-26 — Image-only scope: every Qwen part retired (supersedes the Qwen parts of ADR-XL04, XL05, XL11, XL12, XL17)

**Context:** the team (owner, 2026-11-26) decided the project answers one question: how a model trained on
images only can link written words to their meaning (Gjølbye et al.'s claim). Qwen2.5-VL was trained with text
and OCR data, so its agreement across languages says nothing about that claim. Owner's words: "we think that
using qwen isnt fair because it was also trained with the text but what paper says is how an image model can
understand text" and "we wanna remove all the finetuning and qwen part since it is going out of scope";
answered "Everything Qwen" and "Retire, keep history".

**Decision:** C04, C05, C06, C11, C12 and C13 are `retired`. Their code and committed results stay in git; FINDINGS,
SPEC and the results page no longer report them (C14). In scope and kept: C01–C03, C07, C08 (Part I models,
the DINOv3-H picture path). C09/C10 stay `done`; their Qwen rows are dropped from FINDINGS and the site, and the
flow figure (which draws the Qwen text path) is no longer shown. C11's npz handover to qwen-lora is the owner's
to settle with Uffe.

**Consequences:** older Notes and ADRs about the Qwen paths were true when written. The `crosslang_flow.csv`
Qwen rows stay on disk. SPEC gets a dated scope note; PR #11 (C13) closed unmerged.

## ADR-XL19 — 2026-11-27 — Diffusion pictures out of scope too (supersedes ADR-XL06, XL07, XL15 for reporting)

**Context:** after ADR-XL18 the team (owner, 2026-11-26/27) narrowed the scope further: keep what came before
Qwen and diffusion (Uffe: "i think it's most before anything qwen and diffusion. Then we are good"; owner: "yes
do that no need to change font one"). Pictures drawn by unCLIP only redraw what the encoder vector holds
(C08: photo means labelled right 0.78, so the decoder works); they add no test of how an image-only model reads.

**Decision:** C07 and C08 are `retired`. FINDINGS drops the 8-concept pilot (old section 6) and the picture half of
the cross-language section; the site hides the pictures panel and shows only DINOv3-H's own vectors and the Part I
references in the cross-language table. `docs/diffusion-decode.md` and `.ledgers/plans/diffusion-full-run.md` move
to `oldplans/`. The font section (V+4, Part I models) stays unchanged. Code and results stay in git.

**Consequences:** the cross-language section now rests on C03 alone (with C09's group means for DINOv3-H, which
equal C03's rows). FINDINGS states which languages each section uses (7, 6, English only, or 4 for the fonts).
