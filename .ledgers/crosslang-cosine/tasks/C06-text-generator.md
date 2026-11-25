# C06 — Text generator: Qwen next-token output and replies
REPO: this · Depends: C01, C02 · Status: done
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

The "embedding → text" generator is Qwen2.5-VL-3B answering V+3's question about a word image. For the
same concept in two languages, is what Qwen is about to say the same? Three outputs, one run (ADR-XL05):
(a) the next-token distribution at the answer position (softmax and log-softmax of the logits),
(b) the greedy reply (same normalized reply? correct?), (c) the last-token hidden state that produces
it, at every layer. Read-only use of `src/vlm.py`; independent of Q02.

## Before / After

| | Today | After this task |
|---|---|---|
| "When Qwen sees perro and 狗, does it want to say the same next word?" | Unknown; logits were never saved | `crosslang_text.csv` rows `stage=prob` and `stage=logprob`: cosine and rank-1 of the next-token distributions, all 42 ordered pairs |
| "Do the replies agree across languages?" | Replies exist for en/es/ru/zh (`vlm_behaviour.csv`), never compared pairwise | `crosslang_reply_agreement.csv`: per pair, share with the same normalized reply, chance level, p, share both correct |
| The state that produces the reply | Part V states use a filler slot, not the question | `stage=state, layer=0..36` rows for the question prompt |
| Replies for fr, ar, ja | Not asked (until Q02) | `crosslang_replies.csv` has all 350 |

**Unchanged on purpose:** `src/vlm.py`, `scripts/run_behaviour.py`, `vlm_behaviour*.csv`, the question
text `ASK["pixels", "english"]`, greedy decoding with at most 12 new tokens.

## Non-negotiables
- Qwen lock: no other Qwen job (qwen-lora Q02/Q15/Q16, vlm-completion V04/V06) and no unCLIP decode (C08)
  while this runs. Full run in the background; wait for the notification.
- Inputs: the 50 manifest concepts × 7 languages, words from `load_translations`, images from
  `render_words(words, lang)`, slot `ASK["pixels", "english"]` imported from `scripts.run_behaviour`.
- States: one `VLM.states(images, slots)` call (all 350 slots are the same string, so batches are
  unpadded); keep `["last"]`, `(350, 37, 2048)`. Logits: `VLM.lens(last[:, 36])` in chunks of 50;
  `prob = softmax`, `logprob = log_softmax`, in float64, full vocabulary.
- Replies: `VLM.reply(image, slot, max_new_tokens=12).strip()`, one call per image. `norm_reply` by
  `src.crosslang.normalize_reply`; `correct_en = is_correct(reply, names_of(class_name, []))` with
  `class_name` from `load_class_names()` (as `run_behaviour` :88-90).
- Checks recorded, not tuned: `first_token_ok` = the reply starts with `tokenizer.decode([argmax]).strip()`
  (expected ≥ 98%); replies equal `vlm_behaviour.csv` (route `pixels`, ask `english`) for every language
  that file has (expected ≥ 98%). List every mismatch in Notes.
- Arrays to `EMBEDDINGS_DIR / "crosslang_text_qwen25_vl_3b.npz"`: `words`, `last__{lang}` (50, 37, 2048)
  float32, `logits__{lang}` (50, 151936) float16. Never commit it.

## Context (anchors)
- `src/vlm.py` — `VLM` :73, `states` :109, `lens` :148, `reply` :163, `processor.tokenizer`.
- `scripts/run_behaviour.py` — `ASK` :34; names :86-90; reply loop :106-111 (same call, same arguments).
- `src/behaviour.py` — `names_of` :17, `is_correct` :27.
- `src/crosslang.py` (C02) — `pair_rows`, `lookalike_rows`, `agreement_rows`, `normalize_reply`, `plot_heatmap`.

## Files touched
- `scripts/run_crosslang_text.py` — create (docstring with commands; `--smoke` = 3 concepts × 7
  languages, prints replies and first-token checks, writes nothing)
- `results/<user>/core/crosslang_text.csv` — create (`stage ∈ {state, prob, logprob}`)
- `results/<user>/core/crosslang_text_lookalike.csv` — create (stages `prob` and `state` layer 36)
- `results/<user>/core/crosslang_replies.csv` — create (`lang, word, shown, reply, norm_reply, correct_en,
  argmax_token, first_token_ok`)
- `results/<user>/core/crosslang_reply_agreement.csv` — create (`lang_a, lang_b, n, same, ci_low, ci_high,
  chance_same, p, both_correct`)
- `results/<user>/core/crosslang/heatmap_text_qwen25_vl_3b_pixels_{prob,logprob,state_L36}.png` — create
- `results/<user>/embeddings/crosslang_text_qwen25_vl_3b.npz` — create (gitignored)

## Steps
- [x] Write the script; `--smoke` first (loads Qwen, 21 images; check the printed first-token checks).
      (Script written and dry-run with a stub; `--smoke` run 2026-11-26: 21 of 21 first-token checks, 34 s.)
- [x] Full run in the background; note the wall time (estimate 15-25 minutes: load, one states pass, 350 replies).
- [x] Rows: `state` layers 0-36 (route pixels, readout last), `prob`, `logprob`; look-alike rows; replies
      and agreement tables; three heatmaps.
- [x] Open the heatmaps with Read; open `crosslang_replies.csv` and read 20 replies across languages.
- [x] Run the `verify-experiment` skill.
- [x] Notes: run time; check results; per group mean top1 for `prob` and `state` L36; reply agreement
      for the clean pairs vs chance; which languages reply in their own language instead of English.

## Definition of done
- `crosslang_text.csv` has 39 × 42 rows (37 state layers + prob + logprob); 350 replies; 21 agreement rows.
- Both checks reported in Notes with counts.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
t = pd.read_csv(CORE_DIR / "crosslang_text.csv")
assert len(t) == 39 * 42, len(t)
assert set(t.stage) == {"state", "prob", "logprob"} and t[t.stage == "state"].layer.nunique() == 37
assert ((t.cos_same - t.cos_diff) - t.gap).abs().max() < 1e-6
r = pd.read_csv(CORE_DIR / "crosslang_replies.csv", keep_default_na=False)
assert len(r) == 350 and r.first_token_ok.astype(str).eq("True").mean() >= 0.98, r.first_token_ok.value_counts()
b = pd.read_csv(CORE_DIR / "vlm_behaviour.csv", keep_default_na=False)
b = b[(b.route == "pixels") & (b.ask == "english")]
m = r.merge(b, on=["lang", "word"], suffixes=("", "_b"))
assert len(m) >= 200 and (m.reply == m.reply_b).mean() >= 0.98, (len(m), (m.reply == m.reply_b).mean())
a = pd.read_csv(CORE_DIR / "crosslang_reply_agreement.csv")
assert len(a) == 21
print(t[t.stage.isin(["prob", "logprob"])].groupby("stage").top1.mean().round(3))
print(a[["lang_a", "lang_b", "same", "chance_same", "both_correct"]].round(2).to_string(index=False))
EOF
```

Expected: tests pass; mean rank-1 for `prob` and `logprob`; a 21-row agreement table. (The script itself
is run in Steps, in the background; this command only checks its outputs.)

## Notes

- 2026-11-25 (Kenji's session, lane C): code done, not run. Kenji's Mac has no Qwen, and Kenji decided the
  Qwen runs happen on Ahmet's Mac. Same raqm guard as C11 (`require_raqm` from `scripts/run_qwen_states.py`),
  called before any rendering, in smoke and in the full run.
- Structure: `build_inputs` (manifest words, the shown word per language, `render_words`) → `run_model(vlm,
  images, slot)`, the only part that needs Qwen (one `VLM.states` call for the 350 images, `VLM.lens` on
  `last[:, -1]` in chunks of 50, one `VLM.reply(image, slot, max_new_tokens=12).strip()` per image, lens
  argmax decoded with `vlm.processor.tokenizer`) → `replies_table`, `behaviour_check`, then scoring only
  through `src.crosslang` (`pair_rows`, `lookalike_rows`, `agreement_rows`, `normalize_reply`,
  `plot_heatmap`, `COLUMNS`, `AGREEMENT_COLUMNS`). Rows: `output=text, model=qwen25_vl_3b, route=pixels,
  readout=last`; `stage=state` layers 0-36, `prob` and `logprob` with `layer` empty.
- Dry run on Kenji's Mac with a stub VLM (random `states`, `lens` with the full 151,936-token vocabulary,
  canned `reply`, stub tokenizer), `RESULTS_USER=crosslang-dryrun`, from a scratch file outside the repo.
  `--smoke` printed 21 replies and the checks and wrote nothing. The full pipeline took about 20 s and wrote
  `crosslang_text.csv` (1,638 = 39 × 42 rows, columns = `COLUMNS`, 37 state layers, layer 0 NaN, `layer`
  empty for prob/logprob, gap identity < 1e-6), `crosslang_text_lookalike.csv` (16 rows; look-alike n en-es
  13, en-fr 15, es-fr 20, ja-zh 11, as ADR-XL03), `crosslang_replies.csv` (350), `crosslang_reply_agreement.csv`
  (21), the three heatmaps, and the npz (`words`, `last__{lang}` float32, `logits__{lang}` (50, 151936)
  float16). `behaviour_check` against `results/ahmetsukrukilic/core/vlm_behaviour.csv` merged 200 rows (en, es,
  ru, zh). `results/crosslang-dryrun/` was deleted afterwards; no stub or test was committed.
- Readings written down (none changes a number): `word` in `crosslang_replies.csv` is the English concept
  word (the key of `vlm_behaviour.csv`), `shown` the word in the image; `argmax_token` is
  `tokenizer.decode([argmax])` as is (may start with a space), and `first_token_ok` compares its `.strip()`,
  as the task says, so an argmax that decodes to whitespace only would pass trivially (it would show as a
  blank `argmax_token`). `prob`/`logprob` come from the float32 `VLM.lens` logits in float64; the npz keeps
  float16 logits as the task says, so recomputing from the npz differs in the last digits. CSVs are written
  at full precision (with `%.4f` the Verification's 1e-6 gap check would fail). The look-alike CSV has
  `output, model, route, readout, stage, layer` then `lookalike_rows`' keys.
- The script prints, after the run: the first-token check with every failure, replies vs `vlm_behaviour.csv`
  with every mismatch, the empty normalized replies (ADR-XL13), the share of replies that are the shown word
  itself per language (for the "own language" note), mean top1 by stage (state at layer 36) and pair group
  (all, clean, Latin), and the 21-row agreement table.

### Run on Ahmet's Mac

Use a checkout that contains this commit and lane A's ADR-XL13 change to `agreement_rows` (empty replies
never agree); check `git log --oneline -- src/crosslang.py` shows it. Run from a clean tree. One Qwen job at
a time: never together with C11's run (or qwen-lora Q02/Q15/Q16, vlm-completion V04/V06), and not with the
unCLIP decode (C08).

```bash
.venv/bin/python -c "from src.config import CORE_DIR; print(CORE_DIR)"   # must be results/ahmetsukrukilic/core
.venv/bin/python -c "from PIL import features; print(features.check('raqm'))"   # must print True
.venv/bin/python -m pytest -q tests
.venv/bin/python -m scripts.run_crosslang_text --smoke                 # loads Qwen, 21 images, writes nothing
nohup .venv/bin/python -m scripts.run_crosslang_text > crosslang_text.log 2>&1 &   # 15-25 min; in Claude Code use run_in_background
```

Then run this file's Verification command.

What to check:
- Smoke: the 21 replies look like English words; the first-token check is 21 of 21 (or 20); the reply check
  covers en, es, ru, zh for the 3 concepts (12 rows) and they match.
- Full run: wall time from the log; the first-token check at or above 98% of 350; replies equal to
  `vlm_behaviour.csv` at or above 98% of the 200 rows (en, es, ru, zh). Copy every mismatch and every empty
  reply (ADR-XL13) the log lists into these Notes, with counts.
- Verification passes. Then tick the remaining steps: open the three heatmaps with Read, read 20 replies
  across languages, run `verify-experiment`, and write the Notes asked for in the last step. Commit the
  CSVs and heatmaps; never the npz.
- 2026-11-26 — Run on Ahmet's Mac 2026-11-26, outputs under `results/k3ngi-b/` (owner decision: keep all crosslang outputs in Kenji's folder; `RESULTS_USER=k3ngi-b`). Full run 2,281 s (38 min; estimate was 15–25). 1,638 rows, 350 replies, 21
  agreement rows. Verification passed with `vlm_behaviour.csv` read from `results/ahmetsukrukilic/core/`.
- Checks: first token 350 of 350 replies start with the lens argmax. Replies equal to `vlm_behaviour.csv`
  (route pixels, ask english): 200 of 200 (en, es, ru, zh). The script printed "reply check skipped"
  because that file is not in Kenji's folder; the check was rerun by hand against Ahmet's file with
  `behaviour_check` + `print_checks`. Empty normalized replies: 0.
- Mean top1 (all / clean / Latin): state L36 0.610 / 0.662 / 0.707; prob 0.444 / 0.537 / 0.587; logprob
  0.387 / 0.410 / 0.483 (chance 0.02).
- Reply agreement, clean pairs (same vs chance_same): en–ru 0.40 vs 0.008, en–ar 0.14 vs 0.003, en–ja 0.36
  vs 0.007, en–zh 0.42 vs 0.008 (mean 0.33). All 21 pairs p ≈ 0.001; lowest with ar (0.12–0.16).
- Own-language replies (reply = the shown word): en 1.0, es 0.36, fr 0.48; ru, ar, ja, zh 0. The model
  answers in English for non-Latin scripts and often echoes the word for es/fr (e.g. fr necklace → "collier").
  Correct in English: en 1.0, zh 0.58, ru 0.54, es 0.44, ja 0.44, fr 0.42, ar 0.20.
- 21 replies read: plausible translations or near misses (es hormiga → "Hornet", zh 野兔 → "Wild rabbit",
  ar ابن عرس → "son-in-law", a literal reading of the Arabic word for weasel).
- Heatmaps opened (`prob`, `logprob`, `state_L36`); `verify-experiment` PASS.
