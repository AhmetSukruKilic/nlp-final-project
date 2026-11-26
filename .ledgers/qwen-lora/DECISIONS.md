# Qwen LoRA fine-tune — Decisions (append-only ADR log)

Never edit past entries. Supersede with a new dated entry referencing the one it changes. Prefix
`ADR-QL` (first ledger in this repo; future ledgers pick another prefix). Referenced back into `PLAN.md`.

## ADR-QL01 — 2026-11-25 — Qwen2.5-VL-3B with an own PEFT training loop

**Context:** The owner wants training "at least finetune" and picked the VLM over (1) a head on frozen
DINOv3-H features and (2) LoRA on a Part I vision encoder. Training code options: (A) own loop with
transformers + PEFT, (B) LLaMA-Factory, (C) ms-swift.

**Decision:** Fine-tune `Qwen/Qwen2.5-VL-3B-Instruct`, the Part V model, with LoRA via `peft`, in a short
training loop in this repo (`src/ft_train.py`, `scripts/train_lora.py`) that builds every input with
`src.vlm.VLM.prompt` and the same 224x224 image handling as `src.vlm.VLM._inputs`.

**Why not LLaMA-Factory / ms-swift:** their own data format and chat template would have to be matched to
ours by hand, and choosing exactly which modules get LoRA (LM vs ViT vs merger) is awkward in YAML. A
mismatch between training and evaluation inputs would silently weaken every result.

**Consequences:** We own the loop (padding, label masking, checkpointing). `peft` joins
`requirements.txt`. The 7B model is out of scope.

## ADR-QL02 — 2026-11-25 — Train es, ru, ar; hold out fr, ja; en and zh untouched

**Context:** Part V: word image → photos at the best layer is English 0.90, Mandarin 0.84, Russian 0.50,
Spanish 0.48; French, Arabic, Japanese were never run on Qwen. Options: (A) train some, hold out some;
(B) train all weak languages; (C) measure first, then decide.

**Decision:** Train on Spanish, Russian, Arabic. French and Japanese are held out to test transfer
(French: close spelling to Spanish, the easy transfer; Japanese: different script, the hard one).
English and Mandarin are never trained; they are forgetting checks.

**Why not train all:** no transfer test is left, so a gain could be memorisation of a word list.

**Consequences:** Training names are needed only in es, ru, ar. Q02 must give base numbers for fr, ar, ja
before any comparison.

## ADR-QL03 — 2026-11-25 — Both directions: word image → English, photo → name in X

**Context:** V+3 shows Qwen reads es/ru word images at 0.96–1.00, so reading is not the gap; meaning is.
Options: (A) word image → English; (B) photo → name in X; (C) both.

**Decision:** Both. Word image in X with V+3's `ASK["pixels", "english"]` question → the English name.
Photo with "What is this called in {Language}? Answer with the name only." → the X name.

**Why not one direction:** (A) alone can be solved as translation without touching the photo side; (B)
alone never shows the model the written form.

**Consequences:** The V+3 `english` score on `pixels` uses the training question, so it measures trained
behaviour directly; Part V retrieval uses the question-free template and measures whether the
representation moved. Both are reported, and the difference is part of the finding.

## ADR-QL04 — 2026-11-25 — Two LoRA placements, three seeds each

**Context:** Is the gap in the vision side or in the language model? Options: (A) LM only; (B) compare LM
vs vision; (C) everything.

**Decision:** Run A: LoRA on the 36 LM layers (`q,k,v,o,gate,up,down` projections in
`model.language_model`), vision frozen. Run B: LoRA on the 32 ViT blocks (`qkv, proj, gate_proj,
up_proj, down_proj` in `model.visual.blocks`) and the merger (`model.visual.merger`, about 37M
parameters) fully trained, LM frozen. Seeds 0, 1, 2 for each, after a learning-rate sweep on seed 0.

**Why not everything:** a gain could not be attributed to either side.

**Consequences:** Six final adapters plus six sweep runs. A late-layers-only run is Backlog.

## ADR-QL05 — 2026-11-25 — Leakage-proof class split

**Context:** The invariant forbids test concepts in training. ImageNet has near-duplicates of test names
("tiger" vs "tiger shark").

**Decision:** Training pool = ImageNet-1k classes whose index is not among the 200 rows of
`data/paper_class_names.tsv`. Drop every pool class where any word of any comma-separated synonym
(lower-cased, split on spaces and hyphens) equals any word of any synonym of the 50 sampled test classes.
From the rest, hold out 50 classes as `dev` with `SEED`; the remainder are `train`. Q05 additionally drops
a training row whose name in X equals (case-folded) the test concept's word in X in
`data/translations.tsv`.

**Why not only exclude the 50:** the other 150 paper names stay clean for any later test on all 200.

**Consequences:** About 750 train classes (exact count in `split.tsv`). A unit test pins both rules.

## ADR-QL06 — 2026-11-25 — Data from the ImageNet val parquet, MUSE and the gateway LLM

**Context:** Options for photos: (A) ImageNet val (50 per class, already downloaded); (B) ImageNet train
(140 GB). Names: MUSE + LLM, or LLM only.

**Decision:** Photos from the two val parquet files in `.downloads/imagenet_val/` (rows referenced by file
and row, never copied into the repo). English name = first synonym of the ImageNet class name. Name in X:
MUSE `en-{x}` dictionary entry when the English name is one word and MUSE lists it; otherwise the course
gateway LLM through `src/llm/`, given all synonyms to fix the sense. Source recorded per cell. A native
speaker reviews 30 random rows per language before Q09's final runs.

**Why not ImageNet train:** 140 GB for a gain we do not need: 750 classes x 50 photos is plenty for LoRA.

**Consequences:** Spot-check verdicts are an owner blocker for Q09. Machine translations are a stated
limitation in the write-up.

## ADR-QL07 — 2026-11-25 — DTU HPC with LSF

**Context:** The owner has DTU HPC as a student ("Jeg bruger DTU HPC-computer som student"). DTU uses LSF
(`bsub`, `#BSUB`), not Slurm. Queue names (likely `gpuv100`, `gpua100`) and student access are unverified.

**Decision:** Job files in `hpc/` for LSF. fp16 with loss scaling on V100 (no bf16), bf16 on A100. Q08
verifies queues with `bqueues`/`nodestat` and runs a smoke job before anything long.

**Consequences:** The Mac does tiny smoke runs only. Every HPC job writes its log under `hpc/logs/`
(gitignored).

## ADR-QL08 — 2026-11-25 — Unchanged evaluation with an adapter option

**Context:** The invariant requires the same scorer for base and fine-tuned models.

**Decision:** `src/vlm.VLM` gains `adapter: str | None`; when set, it loads the PEFT adapter and merges it
(`merge_and_unload`) before the hooks are registered, so `model.model.language_model.layers` is the same
object path. `scripts/run_vlm.py`, `run_behaviour.py`, `run_conflict.py` gain `--adapter PATH --tag NAME`;
with a tag, every output name gets `_{tag}` before the extension. Without the options, outputs are
byte-identical to today's. Part V and V+3 run on all 7 languages (Q02); V+1 stays English and Mandarin.

**Consequences:** One code path for every model. The base model's 7-language files become the reference.

## ADR-QL09 — 2026-11-25 — Outside benchmarks chosen by research (Q11)

**Context:** Our 50-word tests alone could hide overfitting to rendered single words.

**Decision:** Q11 picks one multilingual image–text benchmark covering as many of es, ru, ar, fr, ja as
possible and one English benchmark (forgetting check), each verified to run on Qwen2.5-VL with a known
evaluation script and licence. Q11 appends the choice as a new ADR.

**Consequences:** Q13 depends on that ADR.

## ADR-QL10 — 2026-11-25 — Definition of done

**Decision:** Done = `ft_compare.csv` and figure with base vs run A vs run B (mean of 3 seeds, 95%
intervals) for all 7 languages, outside-benchmark table, a `FINDINGS.md` section and a results-page
section, before the report deadline. A null or negative result written up honestly counts as done.

## ADR-QL11 — 2026-11-25 — SPEC Part F

**Decision:** `SPEC.md` gets "Part F. Fine-tuning the VLM" with this plan's fixed settings, written before
any training result exists, and the two "Out of scope" lines that forbid training or fine-tuning are
amended to point at Part F.

## ADR-QL12 — 2026-11-25 — Port the SatIR LLM client

**Context:** Translation of the class names MUSE misses needs an LLM. The owner already has a tested client
for the course gateway in `../../paper/SatIR/src/satir/llm/` (client, cache, cost; tests in
`tests/unit/test_llm_client.py`, `tests/unit/test_llm_cache.py`; config `config/llm.yaml`, base URL
`https://st4011.loping151.net/v1`).

**Decision:** Copy it into `src/llm/` with imports renamed `satir.llm` → `src.llm`, env vars
`SATIR_LLM_*` → `NLP_LLM_*` (key `NLP_LLM_API_KEY`, read from the environment or this repo's `.env`),
config at `config/llm.yaml` with `budget_hkd: 50` and a `translate` stage on `glm-5.3-flash`. `.env` and
`cache/` go into `.gitignore` before any key exists here. The key is never copied by an agent; the owner
sets it.

**Why not a new client:** the existing one already has caching, a spending cap, retries and schema
validation, with tests.

**Consequences:** `requests`, `pydantic`, `pyyaml`, `certifi` join `requirements.txt`. Open question for
the owner: is the `st4011` gateway allowed for the NLP course project (the subdomain suggests another
course)? Q04 cannot make live calls until answered.

## ADR-QL13 — 2026-11-25 — Stage-by-stage diagnostic before and after training

**Context:** The owner raised a debugging question the plan did not answer: when a language fails, is it
because the model never embeds that language's word near its meaning, or because a later stage (the
part that turns an embedding into text, or the diffusion decoder in the DINO pipeline) does not use an
embedding that is fine? Part V measured only the language-model layers (37 states) and the text reply
(V+3); the vision encoder and the merger were never measured. ADR-QL04 trains LoRA on the LM (run A) or on
the ViT + merger (run B) without knowing where the gap is.

**Decision:** Measure every stage of Qwen with the same score, per language (all 7):
- S0 `visual.patch_embed` output (pixels only, a floor), S1 ViT output before the merger (width 1280,
  mean over the image's 256 patches), S2 merger output (width 2048, mean over the image's 64 tokens),
  S3 LM layers 0–36 (the Part V last-token states), S4 the text reply (V+3 `read` and `english`).
- Pairs: word image in X → photo means (meaning) and word image in X → English word image of the same
  concept (agreement across languages).
- Score: rank-1 share, 95% bootstrap interval, centered cosine gap and permutation p, computed with
  `src.vlm.layer_rows` (each set centered on its own mean, as in Part I and V).
- Q15 runs it on the base model and its table is committed before any Q09 result is looked at; it is the
  written prediction for run A vs run B. Q16 runs it on the six adapters.

**Why not cosine values alone:** a raw cosine is inflated by the shared "black text on white" component
and has no reference; rank among the 50 concepts against a permutation baseline is comparable across
stages of different width.

**Why not the DINO → bridge → unCLIP ladder here:** different model and code; it belongs with the
diffusion plans in `.ledgers/plans/`.

**Consequences:** two tasks (Q15, Q16); Q14 depends on Q16. Vision-only forward passes are cheap (no LM),
so Q15 and Q16 run on the Mac. No existing output changes.

## ADR-QL14 — 2026-11-25 — Cosine gate before training (strengthens ADR-QL13)

**Context:** ADR-QL13 only required Q15's table to be committed before Q09's results were read. The owner
asked whether the embeddings should be checked before committing to the hard part (HPC training) at all.
Q15 costs one Q02 run plus a few minutes of vision-only passes; Q09 costs days of HPC work. Part V already
shows es/ru weak at S3 (0.48, 0.50 vs en 0.90) and reading at ceiling at S4, but S1/S2 were never measured.

**Decision:** Q15 is a gate for Q09. Q15 adds centered and raw cosine columns (`cos_match`, `cos_other`,
`cos_match_raw`, `cos_other_raw`) next to rank-1, and records one gate verdict per trained language
(es, ru, ar) in its `## Notes`, by this table, fixed now:

| Q15 shows for the language (pair `pixels_photo`) | Verdict |
|---|---|
| S1 and S2 near chance (interval includes 0.02) and S3 weak | `train-B`: vision run first; run A is not expected to help |
| S1 or S2 clearly above chance, S3 at best layer below English by more than the interval | `train-A`: LM run first |
| S3 best layer within English's interval, only S4 `english` below | `rethink`: the representation is fine, the text output fails; Q09 does not start for this language until a new ADR |
| Chance at every stage S0–S4 | `drop`: no training for this language; report as a limit |
| Within English's interval at S1–S4 | `none`: no gap to close; train only as a control if at all |

Q09 launches only the runs the verdicts allow: run A if any language is `train-A`, run B if any is
`train-B`; both if the verdicts differ across languages. Data work (Q03–Q06) and the training script (Q07)
are not gated: they are cheap and the same for every verdict.

**Consequences:** Q09 depends on Q15. ADR-QL04's "both runs, 3 seeds each" holds only for runs the gate
allows; a skipped run is reported with its verdict.

## ADR-QL15 — 2026-11-25 — Split the ledger into four ordered ledgers

**Context:** The owner found the single 16-task ledger too stacked and asked to separate it, with the
blockers between parts noted.

**Decision:** `.ledgers/qwen-lora/` stays as the umbrella: PLAN.md, this DECISIONS.md (the one shared ADR
log), REFERENCE.md, an index STATE.md, the split-run plan. Tasks move, IDs unchanged, into:
1. `.ledgers/qwen-lora-1-gate/` — Q01, Q02, Q15: SPEC, baselines, cosine gate.
2. `.ledgers/qwen-lora-2-data/` — Q03, Q04, Q05, Q06: split, LLM client, names, dataset.
3. `.ledgers/qwen-lora-3-training/` — Q07, Q08, Q09: script, HPC, runs.
4. `.ledgers/qwen-lora-4-eval/` — Q10, Q11, Q12, Q13, Q16, Q14: adapters, benchmarks, comparison, write-up.
Each has its own STATE.md (with a "Blocked by other ledgers" section), PLAN.md and EXECUTION_PROMPT.md.
Every new ADR still goes into this file.

**Why keep IDs:** other ledgers (vlm-completion, word-vectors, zeroshot-layers) already reference Q02, Q04,
Q05, Q10, Q14 by ID; renumbering would break them silently.

**Consequences:** a session works one sub-ledger. Cross-ledger dependencies are written as `Q06 (2-data)`.

## ADR-QL16 — 2026-11-25 — Q15 and Q16 use the shared extraction from crosslang-cosine C11

**Context:** Q15 was to write its own vision-stage hooks and read S3 from Q02's npz; crosslang-cosine C04/C05
were to wait for Q02/Q15. The owner reversed the direction: "maybe kenji can create embeddings then pass it
to uffe" / "say uffe should wait for kenjis". Embedding files are gitignored, so the hand-over is code via
`main` plus an npz on the team drive (sha256 in the committed `qwen_states_meta.json`) or a regeneration.

**Decision:** Extraction of Qwen embeddings at every stage (S0–S2 vision, LM layers 0–36), for all 7
languages, is owned by `.ledgers/crosslang-cosine/` C11 (`src/qwen_states.py`, `scripts/run_qwen_states.py`,
frozen interface; ADR-XL11 there). Q15 depends on C11, scores its npz and computes the gate; it writes no
hook or pooling code. Q16 builds `VLM(adapter=...)` (Q10) and calls the same `vision_states` / `lm_states`.
Q02 still runs Part V and V+3 for 7 languages (vlm_layers.csv, behaviour summary for S4).

**Consequences:** The gate (Q15) waits for Kenji's C11; C11 has no dependencies and starts first. Q15 itself
becomes a short scoring task (no Qwen job). ADR-QL13's stage definitions are unchanged; only who extracts
changed. Older notes saying Q15 extracts S0–S2 were true when written.

## ADR-QL17 — 2026-11-25 — Uffe runs the Qwen ledgers with his own gateway and HPC access; client source in the repo

**Context:** ADR-QL12 had the owner set the LLM key and ADR-QL07 had jobs run on the owner's DTU HPC
account, which made the owner a blocker for Q04, Q05, Q08, Q09. The owner: "he has all access to those just
add llm gateway from my old implemenation inside plan". The SatIR client lived only on the owner's machine.

**Decision:** Uffe uses his own `NLP_LLM_API_KEY` (in his `.env`) and his own DTU HPC access. The SatIR client
(`client.py`, `cache.py`, `cost.py`, `__init__.py`, `config/llm.yaml`, two test files) is copied verbatim into
`.ledgers/qwen-lora-2-data/reference/satir-llm/` (test files renamed `satir_test_*.py` so pytest never
collects them); Q04 ports from there. No key, `.env` or cache is copied. The gateway-permission blocker is
closed.

**Consequences:** ADR-QL12's port and ADR-QL07's LSF setup stand; only who holds the key and the account
changes. The owner is no longer a blocker for the Qwen ledgers; the native spot check remains.

## ADR-QL18 — 2026-11-25 — Outside benchmarks

**Context:** ADR-QL09 asks for one multilingual image-text benchmark (at least 3 of es, ru, ar, fr, ja,
ideally a trained and a held-out language) and one English benchmark as a forgetting check, both with an
existing harness entry for Qwen2.5-VL. Candidates and the URLs checked are in
`.ledgers/qwen-lora-4-eval/tasks/Q11-pick-outside-benchmarks.md` Notes. The research ran in a cloud
session where arxiv.org and huggingface.co were not reachable, so facts come from GitHub sources
(dataset repos, harness code) and search-result abstracts; open items are listed under Consequences.

**Decision:**
1. **Multilingual: MTVQA** (ByteDance, multilingual text-centric VQA, human expert annotations).
   Languages: AR, DE, FR, IT, JA, KO, RU, TH, VI. Ours covered: ar, ru (trained) and fr, ja (held out),
   4 of 5; Spanish is not in it. The paper reports 6,778 question-answer pairs on 2,116 images. Licence
   CC BY-NC 4.0 (research use allowed). Harness: VLMEvalKit dataset `MTVQA_TEST` (class `MTVQADataset`);
   lmms-eval task `mtvqa`. Metric (VLMEvalKit code): a reply scores 1 if the lower-cased answer, dots
   removed, is a substring of the lower-cased reply; mean x 100 per language and on average; no LLM judge.
   The prompt adds "Answer the question using a word or phrase in the language of the question." We
   report the per-language scores for ar, ru, fr, ja and the average.
2. **English: MMStar** (1,500 multiple-choice questions, 6 capabilities x 250, chosen so the image is
   needed). Harness: VLMEvalKit dataset `MMStar`; lmms-eval task `mmstar`. Metric: accuracy.

**Evaluation command (Q13), VLMEvalKit (Apache-2.0), model key `Qwen2.5-VL-3B-Instruct` in
`vlmeval/config.py`:**

```bash
python run.py --data MTVQA_TEST MMStar --model Qwen2.5-VL-3B-Instruct --work-dir results/<user>/benchmarks --verbose
```

For an adapter: merge it into a full checkpoint (`merge_and_unload()` then `save_pretrained`, the same
merge as ADR-QL08) and add a config entry that is a copy of `Qwen2.5-VL-3B-Instruct` with `model_path`
pointing at that folder. Fallback harness: `python -m lmms_eval --model qwen2_5_vl --model_args
pretrained=<path> --tasks mtvqa,mmstar --batch_size 1`. Use one harness for all 7 models.

**Why not the others:**
- *CVQA*: VLMEvalKit has `CVQA_LOC`/`CVQA_EN`; it may cover Spanish, but its language list, licence and
  per-language sizes could not be checked here (Hugging Face blocked). Culture questions test local
  knowledge more than word-to-meaning. Kept as the option if Spanish coverage is needed (new ADR).
- *MMMB (Parrot)*: en, zh, pt, ar, tr, ru: only 2 of our 5 (ar, ru), no held-out language.
- *xGQA*: de, pt, ru, id, bn, ko, zh plus English: only ru; answers always English.
- *MaXM*: en, fr, hi, he, ro, th, zh: only fr.
- *XM3600*: all 5 languages (36 in all, CC BY 4.0 annotations), but it is captioning: needs CIDEr per
  language with language-specific tokenisation (ja), and no harness entry for it was confirmed.
- *English, MMBench_DEV_EN*: supported in VLMEvalKit (`MMBench_DEV_EN`, `MMBench_DEV_EN_V11`) and
  lmms-eval (`mmbench_en_dev`), but larger and its VLMEvalKit scoring can call an LLM judge. MMStar is
  smaller and was built to need the image.

**Consequences:**
- Spanish has no outside benchmark; its outside evidence is our own Part V and V+3. Stated as a limit.
- MTVQA asks questions about text in photos (signs, documents). It tests reading and answering in the
  language, not our word-to-photo link. A gain there means reading-and-answering improved; no change is
  not evidence against our own result.
- GPU estimate (not measured): MTVQA about 6,800 short generations, under 1 hour per model on one A100;
  MMStar 1,500 questions, under 20 minutes. About 7 to 9 GPU hours for base + 6 adapters.
- Open items for Q13, before the first run: (a) read the base Qwen2.5-VL-3B MTVQA and MMStar scores from
  Table 3 of the Qwen2.5-VL report (arXiv 2502.13923; a model-card copy gives MMStar 55.9, unverified at
  the source) and record them; (b) check the MMStar licence on its dataset card (`Lin-Chen/MMStar`);
  (c) confirm the MTVQA test-set size per language from the TSV; (d) set VLMEvalKit's MCQ answer
  matching to exact matching so no paid API judge is used, and record the flag.

## ADR-QL19 — 2026-11-26 — No native-speaker spot check

**Context:** ADR-QL06 had native speakers review 30 machine-translated training names per language
(es, ru, ar) before Q09's final runs, which made people a blocker for seeds 1 and 2.

**Decision:** Uffe (2026-11-26): drop the spot check, "it does not matter". Q05 writes no
`spot_check.tsv`; Q09's final runs wait only for the gate (Q15) and the sweep.

**Consequences:** Supersedes the spot-check parts of ADR-QL06 and ADR-QL17 (their text stays as history).
The write-up (Q14) states that training names are machine translations not checked by native speakers.

## ADR-QL20 — 2026-11-26 — Every training name from the LLM; MUSE only as a cross-check

**Context:** ADR-QL06 took MUSE's first target for one-word English names. A smoke build (Q06, MUSE-only
names) showed wrong senses, because MUSE sees only the bare word: "safe" → безопасно ("safely"; the class
is a strongbox, сейф), "ski" → تزلج ("skiing"), "file" → ملف (a document; the class is the metal tool).
With no native check (ADR-QL19), nothing would catch them.

**Decision:** Uffe (2026-11-26): every train and dev class goes to the gateway LLM with all its ImageNet
synonyms. MUSE's word is kept in `names.tsv` as `muse_{lang}`, a cross-check only. After the run, the three
cases above are checked by hand; any that are still wrong are corrected and the correction is recorded in
Q05's Notes.

**Consequences:** Supersedes ADR-QL06's MUSE rule. More LLM calls (about 2,270 names, 20 per call), well
under the 50 HKD cap. `source_{lang}` is `llm` for every named cell.

## ADR-QL21 — 2026-11-26 — Outside benchmarks on DTU HPC: in-memory adapter merge, sdpa, exact matching

**Context:** ADR-QL18 runs VLMEvalKit `run.py` and, for an adapter, saves a merged 7.5 GB checkpoint per
adapter. On DTU HPC the home quota is 30 GB (about 26 GB in use once Q09's runs and the benchmark data
are there), and flash-attn is not installed, while VLMEvalKit's `Qwen2VLChat` hard-codes
`attn_implementation="flash_attention_2"`. ADR-QL18's open items (a), (b), (c), (d) are answered here.

**Decision (HPClaude for Uffe):**
1. `scripts/run_ft_benchmarks.py` calls VLMEvalKit's own `build_dataset`, `infer_data_job` and
   `dataset.evaluate` in one process, with the unchanged `Qwen2.5-VL-3B-Instruct` config entry. An adapter
   is merged in memory into the loaded model with `src.vlm.merge_adapter` (the Q10 merge: PEFT
   `merge_and_unload`, plus the trained merger for `vision`). No merged checkpoint is written.
2. Attention is `sdpa` instead of `flash_attention_2`, for the base model and every adapter alike.
3. MMStar is scored with `model="exact_matching"` (no API judge); MTVQA's scorer needs no judge.
4. VLMEvalKit commit `ae086d83b2272d9cbb1087a328c23f6b28994390` (2026-11-25), in `~/q13_work/venv`, a venv
   layered on this repo's `.venv` (a `.pth` entry), so torch 2.15 / transformers 5.24.1 are the same as ours.

**Open items answered:**
- (a) Qwen2.5-VL report (arXiv 2502.13923, Table 3, HTML version): Qwen2.5-VL-3B **MTVQA 24.8**,
  **MMStar 55.9** (7B: 29.2, 63.9).
- (b) MMStar licence: none stated on the dataset card (`Lin-Chen/MMStar`) or the GitHub repo. We only
  evaluate on it and commit no images or questions; the write-up says the licence is unstated.
- (c) MTVQA test set from the TSV: 6,778 questions; DE 1,048, FR 886, IT 884, VI 884, JA 828, RU 756,
  AR 703, KR 558, TH 231.
- (d) As decision 3.

**Consequences:** Supersedes ADR-QL18's merged-checkpoint step and its `run.py` command. bf16 merge on GPU
(VLMEvalKit loads `torch_dtype="auto"`) differs from Q10's float32 merge by rounding only. The base-model
check (within 5 points of 24.8 and 55.9, Q13) also covers the sdpa change.
