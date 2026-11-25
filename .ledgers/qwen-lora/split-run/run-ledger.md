# Run ledger — plan: `.ledgers/qwen-lora/` (Q01–Q16)

Integration: `integration/qwen-lora` in `.worktrees/qwen-lora-int` · planned 2026-11-25 · **not started**
Lives at `.ledgers/qwen-lora/split-run/run-ledger.md`, committed on the integration branch at every
merge. It is the controller's recovery map: after compaction, a usage-limit stop or a new session, trust
it and `git log`. Controller-owned: lanes never write it.

Task files live in the four sub-ledgers since ADR-QL15 (`.ledgers/qwen-lora-1-gate/` … `-4-eval/`); lanes A–D
map roughly onto them (A = 2-data + 3-training, B = Q03, C = 1-gate Q02/Q15 + 4-eval Q10, D = Q01 + Q11).
Q09 additionally waits for Q15's gate (ADR-QL14) and launches only the runs it allows.

How to run it: one controller session (the `split-the-build-for-agents` skill) creates the worktrees
below, dispatches one implementer per task with that skill's `assets/lane-dispatch-template.md`, and merges
each task into `integration/qwen-lora` as soon as it reports DONE. `integration/qwen-lora` reaches `main`
only through a PR (README "Team rules"). Without a controller, the ledger still runs serially with
`EXECUTION_PROMPT.md`; this file only adds parallelism.

## Dependency graph

```
Q01 ─────────────────────────────────────────────── (SPEC; nothing waits on it in code)
Q11 ───────────────────────────────────────────────────────────────┐
Q03 ──┐                                                            │
Q04 ──┴─ Q05 ─ Q06 ─ Q07 ─┬─ Q08 ─ Q09 ─┬─ Q12 ─┐                  │
                          │              └───────┼─ Q13 ◄───────────┘
Q02 ─┬────────────────────┴─ Q10 ────────────────┘                  Q16 ◄─ Q10, Q12, Q15
     └─ Q15 ──────────────────────────────────────────────────────── Q14 ◄─ Q12, Q13, Q16
```

Critical path: Q04 → Q05 → Q06 → Q07 → Q08 → Q09 → Q12 → Q16 → Q14. Most of it is gated by people and the
cluster, not by agents (see "Human gates").

## File matrix (hot spots only; full footprints in each task's `## Files touched`)

| File | Tasks that edit it | Resolution |
|---|---|---|
| `SPEC.md` | Q01, Q14 | Never concurrent (Q14 is last) |
| `scripts/run_vlm.py`, `scripts/run_behaviour.py` | Q02, Q10 | Same lane C, Q02 before Q10 |
| `scripts/build_site.py`, `site/*` | Q02 (conditional), Q14 | Never concurrent |
| `.gitignore` | Q04, Q06, Q07, Q08 | All in lane A (one chain) |
| `requirements.txt` | Q04, Q07, Q13 (conditional) | Q04/Q07 in lane A; Q13 runs after lane A ends |
| `README.md` | Q04, Q08, Q14 | Q04/Q08 in lane A; Q14 last |
| `config/llm.yaml` | Q04, Q05 (conditional) | Lane A |
| `hpc/eval.lsf`, `hpc/setup.sh` | Q08, Q13 | Q13 starts after Q08 merged |
| `src/ft_train.py`, `scripts/train_lora.py` | Q07, Q08 (conditional bug fix) | Lane A |
| `.ledgers/qwen-lora/DECISIONS.md` | Q09, Q11 (append an ADR each) | **Controller-owned**: lanes put the ADR text in their report; the controller appends it at merge |

No file is edited by two lanes that run at the same time.

## Lanes

| Lane | Tasks (in order) | Worktree | Branch | Owns |
|------|------------------|----------|--------|------|
| 0 (hour zero) | none — no surface is shared by concurrent lanes | integration | `integration/qwen-lora` | — |
| A (data → training) | Q04 → Q05 → Q06 → Q07 → Q08 → Q09 | `.worktrees/qwen-lora-a` | `qwen-lora-a` | `src/llm/`, `config/llm.yaml`, `src/ft_names.py`, `src/ft_dataset.py`, `src/ft_train.py`, `scripts/build_ft_names.py`, `scripts/build_ft_dataset.py`, `scripts/train_lora.py`, `scripts/collect_ft_runs.py`, `hpc/`, `data/finetune/names.tsv`, `spot_check.tsv`, `dataset_stats.json`, `.gitignore`, `requirements.txt`, `README.md`, `scripts/setup.sh`, their tests |
| B (split) | Q03 | `.worktrees/qwen-lora-b` | `qwen-lora-b` | `src/ft_split.py`, `scripts/build_ft_split.py`, `tests/test_ft_split.py`, `data/finetune/split.tsv` |
| C (evaluation code) | Q02 → Q15 → Q10 | `.worktrees/qwen-lora-c` | `qwen-lora-c` | `scripts/run_vlm.py`, `scripts/run_behaviour.py`, `scripts/run_conflict.py`, `src/vlm.py`, `src/outputs.py`, `tests/test_vlm.py`, `tests/test_outputs.py`, `src/vlm_stages.py`, `scripts/run_stages.py`, `tests/test_vlm_stages.py`, `scripts/build_site.py` + `site/*` (Q02 only), base `vlm_*` and `vlm_stages*` result files |
| D (docs and research) | Q01 → Q11 | `.worktrees/qwen-lora-d` | `qwen-lora-d` | `SPEC.md`, the Q11 task file's Notes |
| Close | Q12 ∥ Q13, then Q16, then Q14 | integration | `integration/qwen-lora` | Q12: `src/ft_compare.py`, `scripts/ft_compare.py`, tagged results; Q13: `scripts/run_ft_benchmarks.py`, `hpc/eval.lsf` bench branch; Q16: `scripts/run_stages.py`, `src/vlm_stages.py` (edits), tagged stage results; Q14: write-up files |

Start order: A (Q04), B (Q03), C (Q02), D (Q01) at once — 4 implementers, the cap.
- Q05 starts in lane A when Q03 (lane B) **and** Q04 are merged; lane A merges integration forward first.
- Q15 runs in lane C after Q02 **and** after Kenji's `.ledgers/crosslang-cosine/` C11 is merged to `main`
  (ADR-QL16: shared extraction; Q15 only scores the npz, no Qwen job). Lane C merges `main` forward first.
  Q16 likewise needs C11.
- Q10 starts in lane C when Q02 is merged **and** Q07 (lane A) is merged; lane C merges integration
  forward first.
- Q12 and Q13 run in parallel in two fresh worktrees off integration (`qwen-lora-e`, `qwen-lora-f`) once
  Q09 + Q10 (Q12) and Q09 + Q11 (Q13) are merged; their files do not overlap. Q16 follows Q12 in `qwen-lora-e`
  (it reads Q12's tagged outputs). Q14 runs alone at the end.

Splits at file boundaries: none needed.

Controller-owned: `.ledgers/qwen-lora/STATE.md`, every sub-ledger's `STATE.md`, `DECISIONS.md`, this `split-run/` folder, `site/index.html`
(regenerate with `.venv/bin/python -m scripts.build_site` after merging Q02 and Q14).

Single-instance resources:
- **Qwen on the Mac** (float32, about 15 GB; the Mac has 48 GB): at most one lane runs a real Qwen job at
  a time (Q02 full runs, Q07 smoke, Q10 smoke). The controller hands out the "Qwen slot"; other lanes do
  code and unit tests meanwhile. Unit tests never load the real model.
- **LLM gateway and its cache** (`cache/llm.sqlite`): lane A only.
- **DTU HPC account** (Q08, Q09, Q12, Q13): jobs are submitted by the owner or over the owner's SSH key; one
  controller decides the queue order.

## Isolation (preflight, once)

No ports or databases in this project. Per lane worktree:

```bash
git worktree add .worktrees/qwen-lora-int -b integration/qwen-lora main
for L in a b c d; do git -C .worktrees/qwen-lora-int worktree add ../qwen-lora-$L -b qwen-lora-$L integration/qwen-lora; done
# share the big local data by symlink (ignore rules match symlinks, see .gitignore)
for W in .worktrees/qwen-lora-*; do
  ln -s "$PWD/.venv" "$W/.venv"; ln -s "$PWD/.downloads" "$W/.downloads"; ln -s "$PWD/data/fonts" "$W/data/fonts"
  for d in data/photos/*/; do ln -s "$PWD/$d" "$W/${d%/}"; done
  mkdir -p "$W/results/ahmetsukrukilic"; ln -s "$PWD/results/ahmetsukrukilic/embeddings" "$W/results/ahmetsukrukilic/embeddings"
done
```

Checks before the first dispatch:
- `git -C .worktrees/qwen-lora-a status --porcelain` is empty (symlinks ignored).
- `.worktrees/` is ignored or outside the tracked tree (add `.worktrees/` to `.gitignore` in the
  integration branch as the first controller commit if `git status` shows it).
- `.venv/bin/python -m pytest -q tests` passes in every worktree (51 at planning time).
- Results write to `results/<user>/` inside each worktree via `src.config.results_user()`; the shared
  `embeddings/` symlink means lane C's Q02 rewrites the shared `vlm_qwen25_vl_3b.npz` — no other lane
  reads it while Q02 runs (Q10's smoke comes later in the same lane).
- Lane A's `.env` with `NLP_LLM_API_KEY`: the owner creates it in `.worktrees/qwen-lora-a/` only after
  Q04's `.gitignore` change is committed in that lane. Never copied by an agent.

## Contracts (FROZEN)

Every cross-lane consumer waits for its provider's merge, so these are written as interfaces, not stubs.
Changing one needs the controller's ADR.

- `data/finetune/split.tsv` columns `imagenet_index, class_name, english, role` (+ optional `wnid`); `role`
  ∈ {`train`, `dev`} — provider lane B (Q03), consumers lane A (Q05, Q06).
- `src.ft_split.words_of(class_name: str) -> set[str]` (lower-cased words of length ≥ 3 over all
  comma-separated synonyms) — provider Q03, consumers Q05 tests, verification commands.
- Adapter folder: `<run>/adapter/` in PEFT format, `<run>/adapter/merger.safetensors` for `vision` runs,
  `<run>/config.json` with keys `target`, `lr`, `seed`, `dtype`, `git_commit` — provider Q07, consumers
  Q09, Q10, Q12, Q13.
- `src.ft_train.apply_adapter(model, adapter_dir: Path) -> PreTrainedModel` returns the merged, unwrapped
  model (same module paths as the base model) — provider Q07, consumer Q10 (`VLM(adapter=...)`), Q13.
- Tags `{lm,vision}_seed{0,1,2}`; `src.outputs.tagged(name: str, tag: str | None) -> str` — provider Q10,
  consumer Q12.
- `hpc/eval.lsf` env vars `MODE` ∈ {`vlm`, `conflict`, `behaviour`, `bench`}, `ADAPTER`, `TAG` — provider
  Q08, consumers Q12, Q13.

## Human gates (lanes park here; other lanes continue)

| Gate | Blocks | Who |
|---|---|---|
| `st4011` gateway allowed for this course + `NLP_LLM_API_KEY` in lane A's `.env` | Q04 live smoke, Q05 | owner |
| DTU HPC host, queues, `hpc/setup.sh` run, job submissions | Q08, Q09, Q12 (HPC part), Q13 | owner |
| Native spot check of `spot_check.tsv` | Q09 seeds 1–2 | native speakers |
| Team OK on lifting "no training" (PR review of Q01) | merging integration into `main` | team |

Lane A will park at Q04 (live part) and Q08. While it waits, lanes B, C, D and the controller continue.

## Expected gain

Serial: Q01–Q14 one by one. Parallel: Q01, Q02, Q03, Q04, Q11 overlap at the start; Q10 overlaps Q08–Q09;
Q12 and Q13 overlap. The agent-side saving is about 5 task-lengths; the training and HPC waits do not shrink.

## Log

One line per event, append-only:
