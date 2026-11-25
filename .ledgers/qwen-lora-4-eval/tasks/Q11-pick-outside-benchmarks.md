# Q11 — Pick the outside benchmarks
REPO: this · Depends: — · Status: done
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are gonna do 3 as you know gwen was working on chinese bcs it also trained chinese data so lets also finetune it for other languages so we can show a benchmark that we improved model for other languages. BTW  we have super computer dw

Our own tests use 50 rendered words; a fine-tune could overfit to that format. This research task picks
one public multilingual image–text benchmark and one English benchmark (forgetting check) that run on
Qwen2.5-VL-3B, and records the choice as a new ADR (requirement in ADR-QL09). Q13 runs them.

## Before / After

| | Today | After this task |
|---|---|---|
| "Which outside benchmark shows the gain?" | Unanswered | A new ADR titled `ADR-QL{NN} — {date} — Outside benchmarks` in `DECISIONS.md` (next free number; Q09 may have taken one first): two benchmarks, with languages covered, split and size, licence, download, evaluation tool and command, metric, expected base score for Qwen2.5-VL-3B if published, estimated GPU time |
| Q13's task file | Names "the Q11 benchmarks" | Unchanged; Q13 reads the "Outside benchmarks" ADR |

**Unchanged on purpose:** all code. This task writes only the ledger.

## Non-negotiables
- Verify every claim at its source (paper, dataset card, repo). No benchmark from memory alone; record the
  URL you checked for each fact.
- Requirements for the multilingual one: images + text in at least 3 of {es, ru, ar, fr, ja}, ideally
  including a trained language (es/ru/ar) and a held-out one (fr/ja); public; licence allows research use;
  evaluates in under ~4 GPU hours per model on one A100 (7 models: base + 6 adapters).
- English one: a standard VLM benchmark subset that Qwen2.5-VL reports or that a common evaluation tool
  (e.g. lmms-eval, VLMEvalKit) supports.
- Prefer a benchmark with an existing evaluation harness entry for Qwen2.5-VL, so Q13 writes no scorer.
- If nothing meets the multilingual requirement, say so in the ADR and propose the closest option.

## Context (anchors)
- `.ledgers/qwen-lora/DECISIONS.md` ADR-QL09 — the requirement.
- `.ledgers/qwen-lora/PLAN.md` — languages (ADR-QL02).
- `SPEC.md` Part V "Related work to check before citing" — same verification rule.

## Files touched
- `.ledgers/qwen-lora/DECISIONS.md` — edit (append the "Outside benchmarks" ADR)
- `.ledgers/qwen-lora-4-eval/tasks/Q11-pick-outside-benchmarks.md` — edit (Notes: candidates considered, with the
  reason each was kept or rejected)

## Steps
- [x] List 4–6 candidates for the multilingual slot and 2–3 for English (search: multilingual VQA /
      captioning / visual reasoning benchmarks covering Spanish, Russian, Arabic, French, Japanese).
- [x] For each: languages, size, licence, harness support, Qwen2.5-VL-3B published score; checked URLs.
- [x] Pick one per slot by the requirements; append the ADR (context, decision, why not the others,
      consequences incl. GPU-hour estimate and the exact evaluation command).
- [x] Fill `## Notes` with the candidate table.

## Definition of done
- The "Outside benchmarks" ADR exists and names both benchmarks with an evaluation command Q13 can run.

## Verification
`grep -n "^## ADR-QL[0-9]* — .* — Outside benchmarks" .ledgers/qwen-lora/DECISIONS.md && grep -c "http" .ledgers/qwen-lora-4-eval/tasks/Q11-pick-outside-benchmarks.md`

Expected: one ADR heading line; the URL count is at least the number of candidates listed.

## Notes
2026-11-25 (cloud session). Decision: **ADR-QL18** in `.ledgers/qwen-lora/DECISIONS.md`: MTVQA
(multilingual) and MMStar (English), run with VLMEvalKit.

Access limits in this session: arxiv.org and huggingface.co were blocked, so paper tables and dataset
cards could not be opened. Facts below come from GitHub files and from search-result text of the listed
pages. Items not verified at the source are marked and listed as open items in ADR-QL18.

| Candidate | Slot | Our languages | Size | Licence | Harness | Qwen2.5-VL-3B published | Verdict |
|---|---|---|---|---|---|---|---|
| MTVQA | multi | ar, ru, fr, ja | 6,778 QA, 2,116 images (paper) | CC BY-NC 4.0 | VLMEvalKit `MTVQA_TEST`; lmms-eval `mtvqa` | in Qwen2.5-VL report Table 3 (value not read here) | **picked** |
| CVQA | multi | not verified (likely es and others) | 9k to 10k MCQ, 26 to 31 languages | not verified | VLMEvalKit `CVQA_LOC`, `CVQA_EN` | not found | reserve (Spanish) |
| MMMB (Parrot) | multi | ar, ru | 2,000 per language, 6 languages | not checked | VLMEvalKit `MMMB_ar` ... `MMMB_ru` | not found | rejected: 2 of 5, no held-out language |
| xGQA | multi | ru | GQA test in 8 languages | not checked | none confirmed | not found | rejected: 1 of 5, English answers |
| MaXM | multi | fr | 2,142 questions, 7 languages | not checked | none confirmed | not found | rejected: 1 of 5 |
| XM3600 | multi | es, ru, ar, fr, ja | 3,600 images, 36 languages, 261,375 captions | CC BY 4.0 (annotations) | none confirmed | not found | rejected: captioning, no harness |
| MMStar | English | en | 1,500 MCQ | not verified | VLMEvalKit `MMStar`; lmms-eval `mmstar` | 55.9 (model-card copy, unverified) | **picked** |
| MMBench dev EN | English | en | dev split | not checked | VLMEvalKit `MMBench_DEV_EN`, `_V11`; lmms-eval `mmbench_en_dev` | in report Table 3 | rejected: larger, LLM judge |

URLs checked:
- MTVQA: https://github.com/bytedance/MTVQA (README: 9 languages, CC BY-NC 4.0, HF id `ByteDance/MTVQA`);
  https://arxiv.org/abs/2405.11985 (search text: 6,778 QA pairs, 2,116 images).
- VLMEvalKit: https://github.com/open-compass/VLMEvalKit (Apache-2.0, `python run.py --data ... --model ...`);
  https://raw.githubusercontent.com/open-compass/VLMEvalKit/main/vlmeval/dataset/image_vqa.py
  (`MTVQADataset`, `MTVQA_TEST`, substring scoring, prompt suffix);
  https://raw.githubusercontent.com/open-compass/VLMEvalKit/main/vlmeval/dataset/image_mcq.py (`MMStar`,
  `MMBench_DEV_EN`, `MMBench_DEV_EN_V11`, `MMMB_*`, `CVQA_LOC`/`CVQA_EN`);
  https://raw.githubusercontent.com/open-compass/VLMEvalKit/main/vlmeval/config.py (`Qwen2.5-VL-3B-Instruct`).
- lmms-eval: https://github.com/EvolvingLMMs-Lab/lmms-eval (model `qwen2_5_vl`, command format);
  https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/docs/advanced/current_tasks.md (`mtvqa`,
  `mmstar`, `mmbench_en_dev`, `pope`).
- CVQA: https://arxiv.org/abs/2406.05967, https://huggingface.co/datasets/afaji/cvqa (card not reachable).
- MMMB: https://arxiv.org/abs/2406.02539, https://github.com/AIDC-AI/Parrot.
- xGQA: https://github.com/adapter-hub/xgqa, https://arxiv.org/abs/2109.06082.
- MaXM: https://arxiv.org/abs/2209.05401.
- XM3600: https://google.github.io/crossmodal-3600, https://arxiv.org/abs/2205.12522.
- MMStar: https://arxiv.org/abs/2403.20330, https://huggingface.co/datasets/Lin-Chen/MMStar,
  https://huggingface.co/Pine0011/Qwen2.5-VL-3B-Instruct (model-card copy with 55.9).
- Qwen2.5-VL report: https://arxiv.org/abs/2502.13923 (Table 3 lists MTVQA, MMBench, MMStar; not opened).

Verification note: the task's grep `^## ADR-QL[0-9]* — .* — Outside benchmarks` prints two lines, not
one, because the older ADR-QL09 heading ("Outside benchmarks chosen by research (Q11)") also matches. The
new heading is line 271 (ADR-QL18). The command was run unchanged.
