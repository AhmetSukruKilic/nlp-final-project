# C06 report (and the C11 raqm follow-up), lane C

Status: DONE_WITH_CONCERNS. Code is done and dry-run with a stub. The Qwen run is pending on Ahmet's Mac,
as Kenji decided.

Branch `crosslang-cosine-c`. Step 0: merged `crosslang-cosine` (fast-forward to `cd8367a`). The controller's
committed `split-run/C11-report.md` was byte-identical to my untracked copy, so I removed the local copy
first.

## Commits

| sha | message | files |
|---|---|---|
| `9f19330` | C11: refuse to run without raqm (Arabic rendering) | `scripts/run_qwen_states.py`, C11 task file |
| `5c4f725` | C06: Text generator: Qwen next-token output and replies (code) | `scripts/run_crosslang_text.py`, C06 task file |

No AI attribution lines. Files staged by name. No stub, dry-run output or new test file is committed.

## Step 1: C11 raqm guard

- `require_raqm()` in `scripts/run_qwen_states.py`: `from PIL import features`. If `not features.check("raqm")`,
  it calls `sys.exit(...)` with this message: "Pillow has no raqm layout, so Arabic and other complex scripts
  render wrongly. Install it (macOS: brew install fribidi, then reinstall Pillow if needed) and check with:
  python -c ...". The exit code is 1.
- It is called in `main()` right after `parse_args()`, so before any loading or rendering, in smoke and in
  the full run. `--help` still works.
- The meta json records `"raqm": features.version("raqm")`. The docstring mentions the need.
- C11 Notes, "Run on Ahmet's Mac": one line saying the guard exists.
- Check here (no raqm): calling `require_raqm()` on its own prints the message and exits with code 1. I did
  not run `--smoke`.

## Step 2: C06 code

`scripts/run_crosslang_text.py` (docstring with the two commands):

- The script imports `require_raqm` from `scripts/run_qwen_states.py`, so both scripts share one guard.
  It runs before rendering, in smoke and in the full run.
- `build_inputs(n)`: manifest words, the shown word per language (`load_translations`), and `render_words`.
- `run_model(vlm, images, slot)` is the only part that needs Qwen:
  - one `VLM.states` call for all 350 images, with the same slot `ASK["pixels", "english"]` (imported from
    `scripts.run_behaviour`), keeping `["last"]`;
  - `VLM.lens(last[:, -1])` in chunks of 50;
  - one `VLM.reply(image, slot, max_new_tokens=12).strip()` per image;
  - the lens argmax decoded with `vlm.processor.tokenizer.decode`.
- `replies_table`: `lang, word, shown, reply, norm_reply, correct_en, argmax_token, first_token_ok`.
  - `correct_en = is_correct(reply, names_of(class_name, []))`, with class names from `load_class_names()`.
  - `first_token_ok` = the reply starts with `argmax_token.strip()`.
- `behaviour_check`: merges with `CORE_DIR/vlm_behaviour.csv` (route pixels, ask english) on lang and word.
- Scoring goes only through `src.crosslang`:
  - `text_rows` → `crosslang_text.csv`, with `pair_rows` on `last` (state, layers 0-36), then softmax and
    log_softmax (scipy, float64, full vocabulary) for prob and logprob.
  - `lookalike_table` → `crosslang_text_lookalike.csv`, for prob and state at layer 36.
  - `agreement_rows(norm_reply, correct_en)` → `crosslang_reply_agreement.csv`.
  - `plot_heatmap` ×3 → `crosslang/heatmap_text_qwen25_vl_3b_pixels_{prob,logprob,state_L36}.png`.
  - npz `crosslang_text_qwen25_vl_3b.npz`: `words`, `last__{lang}` float32, `logits__{lang}` float16.
- Rows carry `output=text, model=qwen25_vl_3b, route=pixels, readout=last`. `layer` is Int64 (empty for prob
  and logprob). CSVs are written at full precision.
- `--smoke` = 3 concepts × 7 languages. It prints the replies table and the checks, and writes nothing.
- After a full run, the script prints:
  - the first-token check, listing every failure;
  - replies vs `vlm_behaviour.csv`, listing every mismatch;
  - the empty normalized replies (ADR-XL13);
  - the share of replies that are the shown word itself, per language;
  - mean top1 by stage and pair group (all, clean, Latin);
  - the agreement table.
- Task file: only "Write the script" is ticked (with a note that `--smoke` was not run). Status is
  `in_progress (code done, run pending on Ahmet's Mac)`. Notes has the implementation notes and a "Run on
  Ahmet's Mac" block.

## Tests

```
$ .venv/bin/python -m pytest -q tests
74 passed in 10.46s        # 51 + 6 (C11) + 17 (C02); no new test file, as instructed
$ .venv/bin/python -m scripts.run_crosslang_text --help     # imports without a model
usage: run_crosslang_text.py [-h] [--smoke]
$ .venv/bin/python -m scripts.run_qwen_states --help
usage: run_qwen_states.py [-h] [--smoke]
```

## Dry run (stub VLM, no model)

Setup:
- Scratch file outside the repo (session scratchpad `dryrun_c06.py`), run from the worktree root with
  `RESULTS_USER=crosslang-dryrun`.
- In the module, `VLM` was patched to a stub and `require_raqm` to a no-op. Without raqm the Arabic word
  images render wrongly here, which does not matter for a dry run.
- The stub: `states` returns a random (N, 37, 64) array with a shared concept signal and layer 0 constant;
  `lens` = `vectors @ W` with the full V = 151,936; `reply` cycles canned replies, including "..." (empty
  after normalization) and "The cat"; the tokenizer returns " w{i%7}".

1. `--smoke`: 21 replies and the checks printed. The stub saw 1 `states` call and 21 `reply` calls.
   `results/crosslang-dryrun/` was not created.
2. Full run: about 20 s in total (the scoring with the full vocabulary dominates). The stub saw 1 `states`
   call, `lens` chunks `[50]*7` and 350 `reply` calls. Checked against the Definition of done:
   - `crosslang_text.csv`:
     - 1,638 rows = 39 × 42 (state 1,554, prob 42, logprob 42);
     - columns equal `COLUMNS`;
     - state layers exactly 0-36, layer 0 NaN, `layer` empty for prob and logprob;
     - all 42 ordered pairs;
     - `|cos_same - cos_diff - gap| < 1e-6`;
     - single values for output, model, route and readout.
   - `crosslang_text_lookalike.csv`: 16 rows (4 pairs × 2 groups × 2 stages). Look-alike n en-es 13, en-fr
     15, es-fr 20, ja-zh 11 (as ADR-XL03). Layer empty for prob, 36 for state.
   - `crosslang_replies.csv`: 350 rows, the columns as specified, 50 per language in LANGS order;
     "..." → `norm_reply` "" and "The cat" → "cat".
   - `crosslang_reply_agreement.csv`: 21 rows, `AGREEMENT_COLUMNS`, n = 50.
   - The three heatmaps exist. I opened `state_L36`: 7×7 panels, diagonal grey.
   - npz keys: `words`, `last__{lang}` (50, 37, 64) float32, `logits__{lang}` (50, 151936) float16.
   - `behaviour_check` against `results/ahmetsukrukilic/core/vlm_behaviour.csv`: 200 merged rows (en, es,
     ru, zh).
   - Files written: exactly the 4 CSVs, 3 PNGs and 1 npz.
3. `results/crosslang-dryrun/` deleted entirely. `results/` again holds only `ahmetsukrukilic`, `k3ngi-b`
   and `uffe0520`.

(The first attempt stopped on a bug in my own check line, which compared a Series to a dict, after the
script had finished. I fixed the check, deleted the folder and ran again.)

## Run on Ahmet's Mac (in the C06 task file's Notes)

Use a checkout with this commit and lane A's ADR-XL13 change to `agreement_rows`, in a clean tree. One Qwen
job at a time: never together with C11's run, and not with C08.

```bash
.venv/bin/python -c "from src.config import CORE_DIR; print(CORE_DIR)"   # results/ahmetsukrukilic/core
.venv/bin/python -c "from PIL import features; print(features.check('raqm'))"   # True
.venv/bin/python -m pytest -q tests
.venv/bin/python -m scripts.run_crosslang_text --smoke
nohup .venv/bin/python -m scripts.run_crosslang_text > crosslang_text.log 2>&1 &   # 15-25 min
# then the task's Verification command
```

What to check:
- First-token check at or above 98% of 350.
- Replies equal to `vlm_behaviour.csv` at or above 98% of the 200 rows.
- List every mismatch and every empty reply (ADR-XL13) in Notes.
- Then the remaining steps (heatmaps, 20 replies, verify-experiment, Notes), and commit the CSVs and
  heatmaps, never the npz.

## Concerns

1. **ADR-XL13 ordering.** The script calls `agreement_rows` as it is. If the run happens before lane A's
   ADR-XL13 change is merged, empty replies would count as agreeing. The run block says to check for it.
2. **Not run on the real model.** The stub proves the plumbing, file layout and row counts only. The real
   first-token rate, the reply match and the timing are unknown until Ahmet's run.
3. **Whitespace argmax.** `first_token_ok` follows the task literally (`startswith(decode([argmax]).strip())`).
   An argmax that decodes to whitespace only would pass trivially. It would show as a blank `argmax_token`
   in the CSV. This is noted, not changed.
4. **float16 logits.** `prob` and `logprob` come from the float32 lens logits. The npz keeps float16 logits
   as the task says, so rescoring from the npz differs in the last digits (a near-tie in top1 could flip).
5. **Shared guard.** `run_crosslang_text.py` imports `require_raqm` from `scripts/run_qwen_states.py`. That
   is a script-to-script import, as `run_vlm` does with `run_core`. If C11's script ever moves, this import
   moves with it.
6. **Blocked `--smoke` call.** The auto-mode classifier blocked my first Step 1 command because it included
   a `--smoke` call (which would have stopped at the guard here). I verified the guard by calling
   `require_raqm()` on its own instead.
