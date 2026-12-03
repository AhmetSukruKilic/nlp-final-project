# V04 — Route agreement run on 500 words
REPO: this · Depends: V01, V02, V03 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: `SPEC.md` Part V, route agreement ("V in full", :280-288), output per ADR-VC04.

Runs Qwen on 500 English words twice (word image with "." in the slot; blank image with the word typed),
keeps all 37 states, and scores agreement per layer with `src/agreement.py` (V03). Write-up is V08.

## Before / After

| | Today | After this task |
|---|---|---|
| "Do word image and typed word share similarity structure, by layer?" | not measured; FINDINGS §7 says "not done yet" | `vlm_agreement.csv`: 2 read-outs x 37 layers, shared NN and CKA with shuffled means and p |
| A figure for the report | — | `vlm_agreement.png`: by layer, observed vs shuffled, both scores, both read-outs |
| Re-scoring without the model | — | `--from-cache` rebuilds CSV and PNG from `vlm_agreement_qwen25_vl_3b.npz` |

**Unchanged on purpose:** `vlm_layers.csv`, `vlm_logit_lens.csv`, `vlm_meta.json`, the Part V cache
`vlm_qwen25_vl_3b.npz`, `src/vlm.py`, `scripts/run_vlm.py`, the template and `FILLER`.

## Non-negotiables
- SPEC must already contain the V01 agreement details (`grep -c vlm_agreement.csv SPEC.md` ≥ 1). If not,
  stop: V01 is not done.
- Do not edit `src/vlm.py` or `scripts/run_vlm.py`; import from them.
- Inputs exactly as Part V: `pixels` = `render_words(words, "en")` with slot `FILLER`; `text` =
  `blank_images(n)` with the word as slot.
- The npz (about 600 MB) goes to `EMBEDDINGS_DIR` (gitignored). Never commit it.

## Context (anchors)
- `src/paper_vocab.py` (V02) — `agreement_words()`.
- `src/agreement.py` (V03) — `agreement_rows(X, Y, k, n_perm, seed)`.
- `src/vlm.py` — `VLM` :73, `states` :109 (returns `{"last", "mean"}` → `(n, 37, 2048)`), `FILLER` :27,
  `READOUTS` :29, `N_PERM_LAYER` :30, `blank_images` :33, `VLM_KEY`, `VLM_ID` :25-26.
- `scripts/run_vlm.py` — `extract` :51-66 (how routes are built), `plot_layers` :95-120 (figure style),
  `main` :144-231 (smoke / cache / write pattern, `--from-cache` word check :187-190).
- `src/config.py` — `CORE_DIR`, `EMBEDDINGS_DIR`, `SEED`.
- ADR-VC03, ADR-VC04.

## Files touched
- `scripts/run_agreement.py` — create
- `results/<user>/core/vlm_agreement.csv` — create
- `results/<user>/core/vlm_agreement.png` — create
- `results/<user>/embeddings/vlm_agreement_qwen25_vl_3b.npz` — create (gitignored, not committed)

## Steps
- [ ] Write `scripts/run_agreement.py` with a docstring like `scripts/run_conflict.py` :1-11: commands
      `--smoke` (20 words, prints shapes and one row per read-out at the last layer, writes nothing),
      default (500 words), `--from-cache` (no model).
- [ ] Extraction: `vlm.states(render_words(words, "en"), [FILLER] * n)` and
      `vlm.states(blank_images(n), words)`; check shapes `(n, 37, 2048)` and finiteness; save
      `np.savez(cache, words=words, **{f"{r}__{route}": ...})`.
- [ ] Table: for each read-out, `agreement_rows(H[f"{r}__pixels"], H[f"{r}__text"])`; add `model = VLM_KEY`,
      `readout`, `lang = "en"`; write `vlm_agreement.csv` (`float_format="%.4f"`), columns in PLAN order.
- [ ] Figure `vlm_agreement.png`: rows = read-out, columns = shared NN, CKA; observed solid, shuffled mean
      dashed, layer on x; title with `VLM_ID` and n.
- [ ] `--smoke`, then the full run (expect a few minutes for 1,000 forwards, plus scoring), then
      `--from-cache` and `diff` the two CSVs (determinism).
- [ ] Open the figure with Read: labels readable, both read-outs present.
- [ ] Run the `verify-experiment` skill, then check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).
- [ ] Record in `## Notes`: run time, best layer for each score and read-out, the value at layers 0, 12,
      28, 36, and the shuffled mean. Numbers only; interpretation is V08's.

## Definition of done
- `vlm_agreement.csv` has 74 rows (2 read-outs x 37 layers), n = 500, k = 10; layer 0 `last` is NaN.
- `--from-cache` reproduces the CSV byte for byte.
- No published CSV changed (`git status` shows only the two new result files and the script).

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
d = pd.read_csv(CORE_DIR / "vlm_agreement.csv")
cols = ["model", "readout", "layer", "lang", "n", "k", "shared_nn", "shared_nn_null", "shared_nn_p",
        "cka", "cka_null", "cka_p"]
assert list(d.columns) == cols, list(d.columns)
assert len(d) == 74 and set(d.readout) == {"last", "mean"} and sorted(set(d.layer)) == list(range(37))
assert (d.n == 500).all() and (d.k == 10).all() and (d.lang == "en").all()
ok = d.dropna()
assert ok.shared_nn_p.between(1 / 1001 - 1e-9, 1).all() and ok.cka_p.between(1 / 1001 - 1e-9, 1).all()
assert (CORE_DIR / "vlm_agreement.png").exists()
print("vlm_agreement ok:", len(d), "rows,", len(ok), "scored")
EOF
git status --porcelain -- results | grep -v "vlm_agreement" && echo "UNEXPECTED result changes" || echo "only vlm_agreement files changed"
```

Expected: tests pass, `vlm_agreement ok: 74 rows, 73 scored` (or 74 if layer 0 `last` varies; say which
in Notes), `only vlm_agreement files changed`.

## Notes
