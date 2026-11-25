# C06 — Text generator: Qwen next-token output and replies
REPO: this · Depends: C01, C02 · Status: todo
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
- [ ] Write the script; `--smoke` first (loads Qwen, 21 images; check the printed first-token checks).
- [ ] Full run in the background; note the wall time (estimate 15-25 minutes: load, one states pass, 350 replies).
- [ ] Rows: `state` layers 0-36 (route pixels, readout last), `prob`, `logprob`; look-alike rows; replies
      and agreement tables; three heatmaps.
- [ ] Open the heatmaps with Read; open `crosslang_replies.csv` and read 20 replies across languages.
- [ ] Run the `verify-experiment` skill.
- [ ] Notes: run time; check results; per group mean top1 for `prob` and `state` L36; reply agreement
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
