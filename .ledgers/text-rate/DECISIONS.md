# Text-rate experiment — Decisions (append-only ADR log)

Never edit past entries. Supersede with a new dated entry referencing the one it changes. Prefix `ADR-TR`
to avoid collision with `ADR-XL` (crosslang-cosine), `ADR-VC` (vlm-completion), `ADR-QL` (qwen-lora),
`ADR-ZL` (zeroshot-layers). Referenced back into `PLAN.md`.

## ADR-TR01 — 2026-12-21 — Ten classes drawn from the paper's 50

**Context:** Options were (A) binary dog vs not-dog, (B) 10 classes, (C) the paper's 50. Binary cannot
tell reading from guessing (any word image lands in one of two bins). For (B), owner chose 10 of the
paper's 50 concepts over pooled everyday classes such as dog.

**Decision:** `CLASSES = sorted(np.random.default_rng(0).choice([c["word"] for c in manifest["concepts"]], 10, replace=False))`
over `data/photos/manifest.json` in file order. Result, fixed here:
accordion (401), acorn (988), backpack (414), bikini (445), castle (483), crib (520), jay (17),
leopard (288), pelican (144), scorpion (71) — ImageNet index in brackets. Chance for rank-1 is 10%.

**Why not dog:** "dog" is 118 ImageNet breed classes; pooling makes one class far more varied than the
others. Owner chose paper concepts for a clean link to the paper.

**Consequences:** Russian words come from `data/translations.tsv`. The class list is a constant in
`src/textrate.py`; a test checks it against the seed-0 draw.

## ADR-TR02 — 2026-12-21 — Training photos from the ImageNet train split

**Context:** Local `data/photos/` has only 20 val photos per class. Source `benjamin-paine/imagenet-1k-256x256`
has 40 train shards (17.6 GB, checked 2026-12-21 via the HF API) and 2 val shards.

**Decision:** `scripts/textrate_fetch.py` downloads each train shard, keeps rows whose label is one of the 10
indices, decodes to uint8 256×256×3, deletes the shard, and writes `train.npz` (`images`, `labels`, `src_file`,
`src_row`). All 50 val photos per class go to `val.npz`. Labels are 0–9 in `CLASSES` order.

**Why not the local 20 photos:** far too few to train from scratch.

**Consequences:** about 13k train photos (about 2.6 GB in RAM). Eval photos are disjoint from training by
split. The npz files are never committed.

## ADR-TR03 — 2026-12-21 — ResNet-18 from random weights, supervised

**Context:** Options: ViT from scratch (needs far more data), CNN from scratch, pretrained anything (already
saw text in its training photos, spoiling the 0% control).

**Decision:** `torchvision.models.resnet18(weights=None, num_classes=10)`. Input 224. Feature = 512-d output
of the global average pool. Training: SGD momentum 0.9, nesterov, lr 0.2 for batch 256, weight decay 5e-4,
cosine schedule with 3 warm-up epochs, 60 epochs, cross-entropy, mixed precision on CUDA. Augment:
`RandomResizedCrop(224, scale=(0.35, 1.0))`, horizontal flip, then pasting (ADR-TR05), then ImageNet
mean/std normalisation. Eval: resize 256 → center crop 224 (val photos are already 256).

**Why not pretrained:** pretrained ImageNet weights saw text in photos; the 0% run would not be clean.

**Consequences:** The label signal forces photo and pasted word into one class; the gap to label-free
DINOv3 is closed only by T07 (SimCLR).

## ADR-TR04 — 2026-12-21 — Rates 0, 5, 20, 50% with seeds 0, 1, 2

**Decision:** 12 supervised ResNet-18 runs. The seed sets the text subset, the weight init and the data
order. `rate` is an integer percent in run ids (`r00`, `r05`, `r20`, `r50`).

**Consequences:** About 20–30 min per run on A100 (CPU pasting may dominate). The 0% run still contains
whatever text ImageNet photos already have; that is the same for every rate, so the comparison is fair.

## ADR-TR05 — 2026-12-21 — How a word is pasted

**Decision:** `src.textrate.paste_word(img, word, rng)` on a 224×224 uint8 image:
font uniformly from `TRAIN_FONTS`; lowercase word as in `CLASSES`; target text height uniform in
[0.12, 0.30] × 224, shrunk until the text width is ≤ 0.9 × 224; position uniform such that the box fits;
text colour uniform RGB; with probability 0.5 a filled rectangle behind the text (padding 4 px) in a colour
whose luminance differs from the text's by ≥ 0.4 (redraw until true); without the box, the text colour is
redrawn until its luminance differs from the mean luminance of the covered region by ≥ 0.4. Subset per class
= `rng.choice(n_class, round(rate/100 × n_class), replace=False)` with `rng = np.random.default_rng(seed)`
over classes in `CLASSES` order. Pasting happens after crop and flip, so text is never cut off or mirrored.

**Why after crop and flip:** a crop could remove the word and a flip mirrors it; both would weaken the
signal by an amount that varies by rate in hard-to-predict ways.

**Consequences:** Real text in photos is sometimes mirrored or cut; ours never is. Stated in the write-up.

## ADR-TR06 — 2026-12-21 — Train fonts and unseen test fonts

**Decision:** `TRAIN_FONTS = (NotoSans-Regular.ttf, NotoSans-Bold.ttf)`; `TEST_FONTS = TRAIN_FONTS +
(NotoSerif-Regular.ttf, Caveat.ttf)`. Column `font_seen` = True for the first two. All four cover Latin and
Cyrillic (checked 2026-12-21 with fontTools).

## ADR-TR07 — 2026-12-21 — English pasted, English and Russian tested

**Decision:** Only English class words are pasted. Word images are made for English and Russian
(`src.concepts.load_translations("ru")`). Expectation: English rises with rate, Russian stays near chance.
`src/spelling.py` scores every Cyrillic word 0.0 (checked), so the look-alike split uses
`src.textrate.translit_ru` (the fixed table below) then `spelling_similarity(...) >= 0.5`
(`COGNATE` in `scripts/run_core.py`:39). Table: а a, б b, в v, г g, д d, е e, ё e, ж zh, з z, и i, й i,
к k, л l, м m, н n, о o, п p, р r, с s, т t, у u, ф f, х kh, ц ts, ч ch, ш sh, щ shch, ъ "", ы y, ь "",
э e, ю yu, я ya. The split is descriptive only.

**Consequences:** Expected look-alikes: бикини, леопард, пеликан, скорпион, аккордеон (the executing task
records the real split). A Russian hit on a look-alike word is not evidence of reading Russian.

## ADR-TR08 — 2026-12-21 — Main metric: centered cosine rank-1

**Decision:** For each (lang, font, size) set of 10 word images, `S = src.compare.similarity(word_feats,
class_mean_feats, centered=True)`, `ranks = correct_ranks(S)`, hit = rank 1. Class means are over the 50 val
photos per class. Second metric for supervised models: argmax of the head on each word image. Photo
accuracy = head accuracy on the 500 val photos (SimCLR: linear probe, ADR in T07).

## ADR-TR09 — 2026-12-21 — Word-image set and statistics

**Decision:** Sizes `TEST_SIZES = (32, 52, 72)` px passed to `src.render.render_word` (black on white,
centered, width cap `MAX_TEXT_WIDTH`). 10 words × 4 fonts × 3 sizes = 120 images per language. Per-run
rank-1 = mean hit over a language's 120. Intervals: `src.compare.bootstrap_ci` over the 10 per-class hit
shares (each class pools its 12 images, and its 36 across 3 seeds), `N_BOOT`, `SEED` from `src/config.py`.
Per-set p: `permutation_pvalue(S, N_PERM, SEED)`; reported, not gated on.

## ADR-TR10 — 2026-12-21 — Untrained baseline first

**Context:** Owner: "we might first need to check as baseline before training too".

**Decision:** `scripts/textrate_train.py --epochs 0` builds the model with random weights and runs the full
eval. Run ids `resnet18-untrained-s{0,1,2}` (and `vit_s-untrained-s{0,1,2}` in T06; SimCLR needs no untrained run of its own:
its backbone is the same ResNet-18). Untrained runs need no train data, only `val.npz`.

## ADR-TR11 — 2026-12-21 — Gate for the follow-ups

**Decision:** T06 and T07 start only if (a) English rank-1 at r50 is above r00 for each of seeds 0, 1, 2
(same seed compared), and (b) the 95% bootstrap interval (ADR-TR09, over 10 per-class differences of
r50 − r00 pooled across seeds) excludes 0. T05 writes the verdict to `textrate_gate.csv` and STATE.md.
If the gate fails, T06 and T07 are set to `blocked` with the reason, and T08 writes up the null result.

## ADR-TR12 — 2026-12-21 — Colab for all training

**Context:** Owner: "i have access to colab" (Pro tier, A100/L4), and chose Colab over the local M4 Pro for
all training.

**Decision:** `notebooks/textrate_colab.ipynb` clones the public repo on `feature/text-rate`, fetches fonts
and data to `/content`, writes checkpoints to `MyDrive/textrate/ckpt/`, results to
`MyDrive/textrate/results/` and the clone's `results/ahmetsukrukilic/textrate/` (`RESULTS_USER=ahmetsukrukilic`).
Training resumes from the last epoch checkpoint if present. A final optional cell pushes the result files
to `feature/text-rate` using a Colab secret `GH_TOKEN` and git identity from secrets `GIT_NAME`,
`GIT_EMAIL`; otherwise the owner copies `MyDrive/textrate/results/` into the repo by hand.
Scripts pick the device with `src.embed.pick_device()` so they also run on the Mac for smoke tests.

## ADR-TR13 — 2026-12-21 — No tuning on word-image numbers

**Decision:** Hyperparameters above are fixed. If a 0% run reaches < 60% val photo accuracy, one change to
epochs or learning rate is allowed, decided on photo accuracy only, recorded as a new ADR before rerunning
all rates. Word-image numbers are never looked at to choose settings.

## ADR-TR14 — 2026-12-21 — Scrambled English as a second control

**Context:** Owner asked why Russian is the control, then: "yes add scrambled english too". Russian tests a
never-seen alphabet. It cannot tell whether a model that reads English reads the whole word or only its
letters (a CNN could match the set of letter shapes).

**Decision:** A third test language `en_scr`: each class word with its letters shuffled by
`src.textrate.scramble(word, seed=SEED)`: `np.random.default_rng(seed)` permutation of the letters, redrawn
until no position keeps its original letter (at most 10,000 draws, then fail loudly). Fixed result is
written into `src/textrate.py` as `SCRAMBLED` and pinned by a test, so it never drifts. Same 4 fonts ×
3 sizes, so 120 images; each run now has 360 word images (en, ru, en_scr). Scrambled words are never pasted
into training photos. Interpretation, fixed now: English rising with rate while `en_scr` stays near chance
= whole-word reading; `en_scr` rising nearly as much as English = matching letter shapes, not words; both
are reported, neither enters the gate (ADR-TR11 stays on English only).

**Consequences:** Run CSVs hold 360 rows. The `lang` column takes `en`, `ru`, `en_scr`. No extra training runs.

## ADR-TR15 — 2026-12-21 — Train shards are sorted by label: fetch only the shards holding the classes

**Context:** ADR-TR02 and T01 assumed every train shard mixes all 1,000 classes, so one shard would give
about 30 photos per class for the smoke run. T01's first smoke run showed otherwise: `train-00000` holds
labels 0–24 only (32,030 rows, sorted), so `--max-shards 1` gave 1,300 `jay` photos and no other class.
Owner chose the per-class cap over remote row-group reads or blocking T01 (2026-12-21).

**Decision:** `scripts/textrate_fetch.py` reads each train shard's parquet footer (row-group min/max of
`label`, no image bytes) to find the shards whose label range holds one of the 10 classes, and downloads
only those, one at a time, deleting each after reading. `--max-shards` is dropped; `--per-class N` caps
train photos per class (first in file order, counted across shards) and skips shards whose classes are
already full. Smoke = `--per-class 30`. `--shards` stays as a debug override.

**Why not remote row-group reads:** smallest transfer, but remote reads were slow when tried and add a code
path Colab does not need.

**Consequences:** The full run downloads about 9–11 of the 40 shards (about 4–5 GB, not 17.6 GB); with
`--per-class 30` it read shards 0, 2, 5, 11, 16, 17, 19, 20, 39. Train photos and file layout are as in
ADR-TR02. T01's verification command uses `--per-class 30` instead of `--max-shards 1`.

## ADR-TR16 — 2026-12-23 — Part B (rate 20) trains on the Mac

**Context:** Colab would not give the owner two GPU sessions at once (Pro+, 2026-12-23), and runs take about
49 min each on Colab, not 20–30. Owner: "run B in my local". Recorded before the runs (ADR-TR13).

**Decision:** `resnet18-sup-r20-s{0,1,2}` (notebook part B) train on the owner's Mac (M4 Pro, MPS) with the
full data fetched to `.downloads/textrate/`, with the same script, flags and hyperparameters; results go to
`results/ahmetsukrukilic/textrate/runs/`. Colab trains only parts A and C. This overrides, for these three
runs only, ADR-TR12 (all training on Colab) and the "no full fetch on the Mac" guardrail (about 3 GB of npz;
24 GB free).

**Consequences:** On CUDA the script trains with fp16 autocast; on MPS it trains in fp32. So rate 20 differs
from the other rates in numeric precision as well as rate. Accepted as small; the json `device` field says
which runs are affected (`mps`), and the T08 write-up mentions it. The data loader workers on macOS use spawn
and copy the train arrays into each worker every epoch, so the worker count is set from a short timing on the
Mac before the runs; results do not depend on it (per-photo rng from (seed, epoch, index), T03). Timing (3,000 photos, one epoch): 0
workers 20 s, 4 workers 44 s, 8 workers 67 s, identical loss; so `--workers 0`. Full epoch about 80 s, about
80 min per run, so the Mac is GPU-bound and a second run beside it would not shorten the total.

## ADR-TR17 — 2026-12-23 — Drop the follow-ups T06 and T07 (supersedes ADR-TR11's role as a gate)

**Context:** What changed since ADR-TR11: real runs cost more than planned (about 49 min per ResNet-18 run on
Colab, about 80 min on the Mac, ADR-TR16, not 20–30), Colab gives the owner only one GPU session at a time,
and the owner decided (2026-12-23): "skip vit and simclr parts". Decided before any trained word-image number
was read.

**Decision:** T06 (ViT-Small confirm) and T07 (SimCLR ResNet-18) are `retired`; no `vit_s` or `simclr` runs.
ADR-TR11's two conditions are still computed by T05 exactly as written, but as the pre-registered test of
the main result, not as a gate that unlocks anything. T08 writes up the ResNet-18 supervised grid only.

**Consequences:** The write-up lists supervised labels and one architecture among the limits; "does reading
appear without labels" and "does it hold for a ViT" stay open. ADR-TR10's `vit_s-untrained` runs are not
needed. Older task Notes and ADRs that mention T06/T07 or the gate unlocking them were true when written.
`scripts/textrate_train.py` keeps only `resnet18` and `sup` (they were never added), so no code changes.

## ADR-TR18 — 2026-12-23 — Only r20 seed 0 on the Mac; seeds 1 and 2 on Colab (supersedes ADR-TR16 in part)

**Context:** What changed since ADR-TR16: the Mac measured about 85 s per epoch (about 85 min per run, about
4 h for part B), and the owner now has Colab time for more runs (2026-12-23: "do first one then update b i
will continue on colab"). Decided before any trained word-image number was read.

**Decision:** `resnet18-sup-r20-s0` finishes on the Mac (MPS, fp32), as started under ADR-TR16.
`resnet18-sup-r20-s1` and `-s2` train on Colab with notebook B. The notebooks hold a set `ELSEWHERE =
{"resnet18-sup-r20-s0"}` that no notebook ever trains, whatever `SHARD` is.

**Consequences:** One run of 15 is fp32 on MPS; the other 14 trained runs and baselines are fp16 on CUDA. The
json `device` field marks it, and T08 names it in the limits. ADR-TR16's text (all three r20 seeds on the
Mac) was true when written.

## ADR-TR19 — 2026-12-23 — One notebook, unfinished runs in parallel on one GPU (supersedes ADR-TR18 in part)

**Context:** What changed since ADR-TR18: 11 of 15 runs are finished (copied into
`results/ahmetsukrukilic/textrate/runs/`), nothing is running, and the four left (`r05-s2`, `r20-s1`,
`r20-s2`, `r50-s2`) are spread over two Google Drives from separate sessions. The owner asked (2026-12-23)
to delete the A/B/C notebooks and have one notebook that trains the remaining runs in parallel. The r00 runs
were trained on both Drives at different commits and gave byte-identical CSVs, so where a run trains does
not change its result. Decided before any trained word-image number was read.

**Decision:** `textrate_colab_A/B/C.ipynb`, `SHARD` and `ELSEWHERE` are removed. `textrate_colab.ipynb`
skips a run whose json is on Drive or committed in the repo, and trains the rest `PARALLEL` (default 4) at a
time, one subprocess each, the CPUs split between them as `--workers`. `r20-s0` is skipped because its json
is committed, not through a set.

**Consequences:** The finished runs must be committed and pushed before the notebook runs, or it trains them
again. A run's checkpoint resumes only if it is in the Drive the session mounts, so the owner moves
`r05-s2.pt` into the Drive that holds the others. ADR-TR18's text (notebook B, `ELSEWHERE`) was true when
written.
