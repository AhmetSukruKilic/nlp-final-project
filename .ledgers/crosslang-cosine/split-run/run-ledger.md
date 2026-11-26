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
- `ADR-XL12: appended by controller (2c8ef0c) before dispatch — C11 npz also stores mean__text_{lang}`
- `C02: dispatched lane A (BASE 1ef2911)`
- `C01: dispatched lane B (BASE 1ef2911, merges 2c8ef0c first)`
- `C11 (code): dispatched lane C (BASE 1ef2911, merges 2c8ef0c first)`
- `ctrl: run_core on Kenji's Mac, 270 s; metrics differ from Ahmet's (Pillow without raqm: Arabic reversed) — not committed, STATE Open blockers 3`
- `ctrl: bridge cache build started (generate.bridge_data, unCLIP download)`
- `C01: implemented 3f64aba (DONE_WITH_CONCERNS: wording notes for XL02/XL10, C09 stale deviation → STATE backlog)`
- `C01: complete (2c8ef0c..3f64aba, verification passed: 51 tests, heading line 385, 22 crosslang_ mentions, one removed line = status line)`
- `C01: merged into integration (db8d07f); forwarded to lanes: none needed now (lane B gets it by branching)`
- `C02: implemented 60bcf1d (DONE_WITH_CONCERNS: verification command's `-q ... -v` cancel, so `grep -c PASSED` prints 0 for any code; with `-v` alone 17 PASSED; full suite 68 passed; import check ok)`
- `C02: complete (1ef2911..60bcf1d, verification passed except the command defect above)`
- `C02: merged into integration; ADR-XL13 appended (empty output never agrees) → follow-up commit in lane A before C03`
- `C11 (code): implemented 7a43732 (DONE_WITH_CONCERNS: not run on the real model; only S1 is in window order in 5.24.1; fallback for older transformers untested)`
- `C11 (code): complete (2c8ef0c..7a43732, pytest 57 passed, --help imports without a model)`
- `C11 (code): merged into integration; STATE row in_progress (run pending on Ahmet's Mac)`
- `C02 follow-up (ADR-XL13) + C03 phase 1: dispatched lane A (resumed)`
- `ctrl: bridge cache built (generate.bridge_data, 4750 photos, lambda 1.0, held-out cosine 0.6163 = pilot, 903 s incl. unCLIP download)`
- `C06 code + C11 raqm guard: dispatched lane C (resumed)`
- `C07 phase 1 (code): dispatched lane B (resumed)`
- `C02 follow-up: df66eea (ADR-XL13; NaN also counts as empty, for CSV round trips — cannot change a planned number)`
- `C03 phase 1: 45144f3 (script only; Verification passed on pre-fix arrays; outputs not committed)`
- `lane A: merged into integration (XL13 fix + C03 script); C03 phase 2 waits for the Part I rerun (staging folder results/k3ngi-b-rerun/)`
- `ctrl: Kenji installed fribidi (raqm 0.11.0); Arabic renders pixel-identical to Ahmet's; run_core rerun (232 s) matches Ahmet's metrics.csv on all 78 rows; moved into results/k3ngi-b/ and committed`
- `C07 phase 1: 91aeec5 (script only; Verification passed on pre-fix arrays; lambda 1.0, held-out 0.6163; outputs deleted)`
- `C11 raqm guard 9f19330 + C06 code 5c4f725 (stub dry run: 39x42 rows, 350 replies, 21 agreement rows; real run pending on Ahmet's Mac)`
- `lanes B, C: merged into integration; 75 tests passed`
- `ADR-XL14 appended (C09: every step required, 2x2 figure) before C09 is dispatched`
- `C03 phase 2 + C04/C05 code: dispatched lane A; C07 phase 2: dispatched lane B; C09 code: dispatched lane C`
- `Kenji's decisions: one PR to main when the lanes finish; Ahmet runs C11, C06 and the final assembly (C03-C05, C07 reruns, C09) in results/ahmetsukrukilic/; Kenji's folder keeps C03/C07 as his reproduction`
- `C07: implemented 85fb9fa (look-alike columns as C03) + aa7a0ca (outputs); DONE; verify-experiment PASS; dino rows = metrics.csv dinov3_h to 4.7e-5; mean top1 all/clean/Latin: dino 0.119/0.097/0.383, bridge 0.117/0.108/0.360`
- `C07: merged into integration; cross-check against crosslang_embeddings.csv pending C03 phase 2 merge; lane B finished (C08 blocked on owner)`
- `C03 phase 2: implemented 9860094 on lane A (126 rows, 24 look-alike rows, 3 heatmaps on fixed raqm Part I arrays; verify-experiment PASS) and merged into integration`
- `C09 (code): implemented eaeb9b7 on lane C (scripts/run_crosslang_compare.py, ADR-XL14 2x2 figure and strict step check) and merged into integration`
- `C04/C05 (code): load_qwen_lm, load_qwen_stages, plot_lm_layers, qwen_lm_figures in scripts/run_crosslang_embed.py verified and committed on integration; C07 vs C03 cross-check PASS (max top1 diff 0.0, max gap diff 4.4e-8)`
- `cleanup: lane worktrees and temporary local branches crosslang-cosine-{a,b,c} removed; ready for PR / Ahmet's Mac runs`
