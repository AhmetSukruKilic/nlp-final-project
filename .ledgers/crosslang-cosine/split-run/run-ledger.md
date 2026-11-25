# Run ledger — plan: .ledgers/crosslang-cosine/

Integration: `crosslang-cosine` in `nlp-final-project/` (the main checkout) · started 2026-11-25
Lives at `.ledgers/crosslang-cosine/split-run/run-ledger.md`, committed on the integration branch at
every merge. It is the controller's recovery map: after compaction, a usage-limit stop or a new session,
trust it and `git log`. Controller-owned: lanes never write it.

Machine: Kenji's Mac (M3 Pro, 18 GB). Owner decisions this session (Kenji, 2026-11-25): run as many tasks
as possible; Qwen runs (C11 full run, C06) happen on Ahmet's Mac, not here (Qwen float32 is about 15 GB);
Part I embeddings and the bridge cache are regenerated here; Kenji's Part I rerun (`run_core` outputs in
`results/k3ngi-b/core/`) is committed; ADR-XL07/XL08 are not confirmed, so C08 stays blocked.

## Lanes

| Lane | Tasks (in order) | Worktree | Branch | Owns |
|------|------------------|----------|--------|------|
| ctrl | setup, `run_core`, bridge cache (`generate.bridge_data`) | integration | `crosslang-cosine` | `results/k3ngi-b/core/` Part I outputs, `results/k3ngi-b/embeddings/` |
| A | C02 → C03 → C04 (code) → C05 (code) | `../nlp-final-project.worktrees/crosslang-a` | `crosslang-cosine-a` | `src/crosslang.py`, `tests/test_crosslang.py`, then `scripts/run_crosslang_embed.py`, `crosslang_embeddings*.csv`, `crosslang/heatmap_embedding_*` |
| B | C01 → C07 | `../nlp-final-project.worktrees/crosslang-b` | `crosslang-cosine-b` | `SPEC.md`, then `scripts/run_crosslang_pictures.py`, `crosslang_pictures*.csv`, `crosslang/heatmap_picture_*` |
| C | C11 (code) → C06 (code) | `../nlp-final-project.worktrees/crosslang-c` | `crosslang-cosine-c` | `src/qwen_states.py`, `scripts/run_qwen_states.py`, `tests/test_qwen_states.py`, then `scripts/run_crosslang_text.py` |

No ports or databases. Shared read-only through gitignored symlinks in each worktree: `.venv`,
`data/fonts`, `results/k3ngi-b/embeddings` (all point at the main checkout).

Splits at file boundaries: C11, C06, C04, C05 are split into "code + tests here" and "run on Ahmet's Mac"
(the run half stays open in STATE.md). C03 and C07 start only after C02 (scorer) and C01 (SPEC X,
fixed before seen) are merged.

Controller-owned: `.ledgers/crosslang-cosine/STATE.md`, `DECISIONS.md` (lanes report a needed ADR and
stop; the controller appends it), this run ledger, other ledgers' files (`.ledgers/qwen-lora-1-gate/STATE.md`).
Single-instance resources: the machine's memory — model jobs (`run_core`, bridge cache) run only in the
controller, one at a time; lanes run tests and seconds-long scripts only, and never load Qwen or unCLIP.

## Contracts (FROZEN)

- `src.crosslang` API (`LANGS, PAIRS, LOOKALIKE_PAIRS, CLEAN_PAIRS, COGNATE, COLUMNS, pair_rows,
  pair_rows_cross, lookalike_rows, agreement_rows, normalize_reply, best_layer, plot_heatmap`) — provider
  lane A (C02), consumers lanes A, B, C — signatures in `tasks/C02-scoring-module.md`.
- `src.qwen_states` API (`VISION_STAGES, vision_states, lm_states`) and the npz keys — provider lane C
  (C11), consumers C04, C05, qwen-lora Q15, Q16 — `tasks/C11-shared-qwen-states.md` "FROZEN interface".

## Log

- `setup: scripts/setup.sh on Kenji's Mac, 51 tests passed (transformers 5.24.1, torch 2.15.0)`
- `worktrees: lanes a, b, c created from crosslang-cosine at 1ef2911`
