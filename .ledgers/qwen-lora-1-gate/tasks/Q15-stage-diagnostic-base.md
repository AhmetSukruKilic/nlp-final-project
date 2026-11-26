# Q15 — Stage diagnostic on the base model
REPO: this · Depends: Q02, C11 (crosslang-cosine) · Status: done
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think

> so based on these how do we need to update @.ledgers/qwen-lora/ ledger

When a language fails in Qwen, this task says at which stage: the pixels (S0), the vision encoder (S1),
the merger (S2), the language-model layers (S3) or the text reply (S4). Same score at every stage, all 7
languages, base model only (ADR-QL13). It is the **gate** for training (ADR-QL14): its per-language verdict
decides whether Q09 trains run A (LM LoRA), run B (vision LoRA), both, or neither. Q16 repeats it on the
adapters.

## Before / After

| | Today | After this task |
|---|---|---|
| "Does Qwen's vision encoder already put a Spanish word near its photos?" | Unknown: only LM layers and replies were ever measured | `vlm_stages.csv` row: stage S1, `pair = pixels_photo`, `lang = es`, rank-1 with interval |
| "Where does Russian lose its meaning?" | Guess | One line per language in `vlm_stages.png` across S0 → S4; the drop is visible |
| "Do the languages agree with each other inside the model?" | Only LM layers, en↔zh (Part V cross-language pairs) | `pair = pixels_X_pixels_en` at every stage for all 6 non-English languages |
| Raw cosine numbers | Not comparable across stages | Rank-1 among 50, centered cosine gap and permutation p per stage, plus the mean cosine of right pairs and of wrong pairs, centered and raw |
| "Should we train, and which run?" | Decided blind | `vlm_gate.csv`: one verdict per trained language (es, ru, ar) by ADR-QL14's table |

**Unchanged on purpose:** `src/vlm.py`, `scripts/run_vlm.py`, `scripts/run_behaviour.py`, every existing
`vlm_*` output file, and `src/qwen_states.py` (Kenji's, C11). This task only reads C11's npz and Q02's CSVs and adds new files.

## Non-negotiables
- Score with `src.vlm.layer_rows` (centering, rank-1, bootstrap interval, gap, permutation p) — one call per
  stage with arrays shaped `(n, 1, D)`; no new scoring code. **Embeddings come from Kenji's ledger
  (ADR-QL16):** S0–S3 from `EMBEDDINGS_DIR / "qwen_states_qwen25_vl_3b.npz"` written by
  `.ledgers/crosslang-cosine/` C11 (`S0__pixels_{lang}`, `S1__…`, `S2__…`, `S0__photo` …, and
  `last__pixels_{lang}`, `last__photo` for S3) — take the file from the team drive and check its sha256
  against `qwen_states_meta.json`, or regenerate it with `.venv/bin/python -m scripts.run_qwen_states`.
  S4 rows from Q02's `vlm_behaviour_summary.csv` (`correct` for `read`, `correct_en` for `english`, route
  `pixels`).
- **Do not write hook or pooling code here.** Extraction lives in `src/qwen_states.py` (C11, frozen
  interface). If it does not fit, stop and ask for an ADR in both ledgers.
- Cosine columns per row: `cos_match`, `cos_other` (centered; their difference equals `gap`) and
  `cos_match_raw`, `cos_other_raw` (no centering). Compute them from the same matrices `layer_rows` uses
  (`src.compare.similarity(..., centered=True/False)`), diagonal mean vs off-diagonal mean.
- Verdicts follow ADR-QL14's table exactly, using `pair = pixels_photo`, S3 at the language's best layer
  (last-token read-out) and S4 `english`. "Near chance" = the 95% interval includes 0.02; "below
  English" = the language's upper bound is below English's lower bound. Write the rule in code
  (`gate_verdict(rows, lang) -> str`) so the verdict is reproducible, not judged by eye.

## Context (anchors)
- `src/vlm.py` — `layer_rows` :49 (scoring).
- `.ledgers/crosslang-cosine/tasks/C11-shared-qwen-states.md` — the frozen npz keys and `src/qwen_states.py`
  interface; how S0/S1/S2 are pooled.
- `scripts/run_behaviour.py` — `vlm_behaviour_summary.csv` columns (`lang, route, ask, n, correct, ...`).
- `src/compare.py` — `similarity`, `correct_ranks`, `bootstrap_ci`, `match_gap`, `permutation_pvalue`.
- Blocked until both are on `main`: Q02 (7-language behaviour summary for S4) and crosslang-cosine C11
  (the embeddings). Check `.ledgers/crosslang-cosine/STATE.md` row C11 = `done`.

## Files touched
- `src/vlm_stages.py` — create (`stage_rows(states, photo_states, en_states) -> list[dict]`, cosine columns,
  `gate_verdict(rows, lang) -> str`; scoring only, no extraction)
- `scripts/run_stages.py` — create (docstring with commands; `--smoke` = 3 concepts, writes nothing)
- `tests/test_vlm_stages.py` — create
- `results/<user>/core/vlm_stages.csv` — create (`stage, layer, pair, lang, n, top1, ci_low, ci_high,
  median_rank, gap, p, cos_match, cos_other, cos_match_raw, cos_other_raw`; `layer` only for S3, empty
  otherwise)
- `results/<user>/core/vlm_gate.csv` — create (`lang, verdict, s1_top1, s2_top1, s3_best_top1, s3_best_layer,
  s4_english, en_s3_best_top1`; rows es, ru, ar)
- `results/<user>/core/vlm_stages.png` — create

## Steps
- [x] Get C11's npz (team drive + sha256 check, or regenerate); print its keys.
- [x] Write `src/vlm_stages.py` (scoring and gate only).
- [x] Tests (synthetic arrays, no model): (1) `stage_rows` on synthetic data where
      only stage S2 carries the concept gives top1 ≈ 1 at S2 and near chance at S0; (2) `cos_match -
      cos_other == gap` on random data; (3) `gate_verdict` returns each of the five verdicts on five
      hand-made row sets, one per row of ADR-QL14's table.
- [x] `--smoke`, then the full run (reads the npz; seconds, no Qwen job).
- [x] Add S3 rows (layers 0–36, from C11's npz) and S4 rows (from Q02's behaviour summary); write the CSV and the figure (x: S0, S1,
      S2, S3 at layers 0/12/24/36 plus best, S4; one line per language; two panels: meaning, agreement).
- [x] Open the figure with Read; run `verify-experiment`.
- [x] Write `vlm_gate.csv` with `gate_verdict`; open it and check each verdict against the figure.
- [x] In `## Notes`, write one line per language: the stage where its rank-1 first falls below English,
      the cosine pattern there (right pairs low, or wrong pairs high), and the verdict. End with the runs
      the gate allows Q09 to launch. This is what `.ledgers/qwen-lora-3-training/` Q09 reads.

## Definition of done
- `vlm_stages.csv` has S0, S1, S2, S3 (37 layers), S4 rows for all 7 languages and both pairs (S4 only for
  meaning), with the four cosine columns.
- `vlm_gate.csv` has a verdict for es, ru, ar; `## Notes` names the runs Q09 may launch.
- S3 rows equal the matching `vlm_layers.csv` rows from Q02 (same scorer, same states).

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.run_stages && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
s = pd.read_csv(CORE_DIR / "vlm_stages.csv")
assert set(s.stage) == {"S0", "S1", "S2", "S3", "S4"}, set(s.stage)
assert set(s.lang.dropna()) == {"en", "es", "fr", "ru", "ar", "ja", "zh"}
l = pd.read_csv(CORE_DIR / "vlm_layers.csv")
l = l[(l.readout == "last") & (l.pair == "pixels_photo")][["lang", "layer", "top1"]]
m = s[(s.stage == "S3") & (s.pair == "pixels_photo")].merge(l, on=["lang", "layer"], suffixes=("", "_v"))
assert len(m) == 7 * 37 and (m.top1 - m.top1_v).abs().max() < 1e-9, "S3 must equal Part V"
assert {"cos_match", "cos_other", "cos_match_raw", "cos_other_raw"} <= set(s.columns)
assert ((s.cos_match - s.cos_other) - s.gap).abs().max() < 1e-6, "gap must equal cos_match - cos_other"
g = pd.read_csv(CORE_DIR / "vlm_gate.csv")
assert set(g.lang) == {"es", "ru", "ar"} and set(g.verdict) <= {"train-A", "train-B", "rethink", "drop", "none"}
print(s[s.stage.isin(["S0", "S1", "S2"]) & (s.pair == "pixels_photo")].pivot(index="lang", columns="stage", values="top1"))
print(g.to_string(index=False))
EOF
```

Expected: tests pass; the run finishes; a 7 x 3 table of rank-1 shares for S0, S1, S2; the gate table.

## Notes

2026-11-26 (HPClaude on DTU HPC, for Uffe):
- **C11's npz regenerated on CUDA**, not taken from the team drive. Kenji's `scripts/run_qwen_states.py`
  ran unchanged from a detached worktree of `origin/crosslang-cosine` (f2a541b), LSF job 30385343 on an
  NVIDIA L40S, 167 s. sha256 `aefa3b3101fd0a0ca1a297db4c4a21df7cc106ec6c9c41149c3d6301007699de` (Kenji's MPS
  file is `88f01951…`; bytes differ across devices). Reason: Q15's check needs S3 to equal `vlm_layers.csv`
  to 1e-9, and Q02's `vlm_layers.csv` is the CUDA run (22 MPS/CUDA near-tie rows differ). C11's own
  Verification against Q02's CUDA `vlm_layers.csv`: Part V reproduced for all 7 languages. Meta copied to
  `results/uffe0520/core/qwen_states_meta.json`.
- S4 is built from Q02's per-reply table `vlm_behaviour.csv` (`correct_en`, route pixels, ask english), with
  a bootstrap interval; the summary CSV has no interval and no `correct_en` column.
- `vlm_stages.csv` is written at full precision: at 4 decimals the "gap = cos_match − cos_other to 1e-6"
  check fails on rounding alone.
- Gate rule in code (`src/vlm_stages.gate_verdict`), ADR-QL14's table in order (drop first); a case the table
  does not cover returns `rethink`. S3 = best `pixels_photo` last-token layer (ties → lowest layer).
- Verification run verbatim: 105 tests passed; S0–S2 table and gate printed.

Per language (pair `pixels_photo`, rank-1 [95% CI]; English: S1 0.12 [0.04, 0.22], S2 0.56 [0.42, 0.70],
S3 L36 0.90 [0.82, 0.98], S4 1.00):
- **es → train-A.** S1 0.10 [0.02, 0.20], S2 0.18 [0.08, 0.30] (above chance), S3 best L36 0.48
  [0.34, 0.62], below English's 0.82 from S2 on. At S2 the right pairs are low (cos_match 0.05 vs English
  0.14), wrong pairs at 0. The vision side carries some meaning; the LM does not finish the job.
- **ru → train-B (borderline).** S1 0.06 [0.00, 0.14], S2 0.10 [0.02, 0.18]: the S2 interval touches chance
  exactly, so "near chance" holds; one more hit at S2 would make it train-A. S3 best L32 0.50 [0.36, 0.64],
  below English. Falls below English at S2 (right pairs low: cos_match 0.03).
- **ar → train-B.** S1 0.00, S2 0.06 [0.00, 0.12], S3 best L36 0.20 [0.10, 0.32], S4 0.20. Below English from
  S2 on; at S2 right pairs low (cos_match 0.015).
- **Runs the gate allows Q09 to launch: both run A (LM LoRA, for es) and run B (vision LoRA, for ru, ar).**
