# C11 — Shared Qwen embedding extraction (all stages, 7 languages)
REPO: this · Depends: — · Status: in_progress (run and reproduction done; team-drive upload and merge to main pending)
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> maybe kenji can create embeddings then pass it to uffe

> say uffe should wait for kenjis

> i meant actually cos ledger for output of different language's same meaning words

This ledger (Kenji) writes the one piece of code that extracts Qwen2.5-VL-3B embeddings at every stage,
for word images in all 7 languages, typed words and photos, and runs it on the base model. The Qwen
ledgers (Uffe) wait for it and import it: `.ledgers/qwen-lora-1-gate/` Q15 (the training gate) scores these
arrays, and `.ledgers/qwen-lora-4-eval/` Q16 calls the same functions on fine-tuned adapters. One code path
for base and adapters (ADR-XL11, ADR-QL16). Runs first in this ledger; nothing blocks it.

## Before / After

| | Today | After this task |
|---|---|---|
| Qwen vision-encoder / merger embeddings | Never extracted | `S0`, `S1`, `S2` arrays per language in `qwen_states_qwen25_vl_3b.npz` |
| Qwen LM-layer embeddings for fr, ar, ja | Missing (Part V has en/es/ru/zh) | `last__pixels_{lang}`, `mean__pixels_{lang}`, `last__text_{lang}` for all 7 languages |
| Uffe's gate (Q15) and Q16 | Would write their own hook code | `from src.qwen_states import vision_states, lm_states` — frozen interface below |
| Handing the embeddings over | — | Code via git (PR merged to `main`); the npz itself via the team drive with the sha256 in the committed `qwen_states_meta.json`, or regenerated with one command — both give the same arrays |

**Unchanged on purpose:** `src/vlm.py`, `scripts/run_vlm.py`, `scripts/run_behaviour.py` (read-only use;
qwen-lora Q02/Q10 edit them), every existing `vlm_*` output.

## FROZEN interface (consumers: crosslang C04, C05; qwen-lora Q15, Q16)

```python
# src/qwen_states.py
VISION_STAGES = ("S0", "S1", "S2")   # patch_embed output, ViT output (pre-merger), merger output

def vision_states(vlm: "src.vlm.VLM", images: np.ndarray, batch_size: int = 16) -> dict[str, np.ndarray]:
    """(N,224,224,3) uint8 -> {"S0": (N,1280), "S1": (N,1280), "S2": (N,2048)} float32, mean-pooled per image.
    Runs only vlm.model.model.visual (no language model). Works on any VLM instance, base or adapter-merged."""

def lm_states(vlm: "src.vlm.VLM", images: np.ndarray, slots: list[str]) -> dict[str, np.ndarray]:
    """Thin wrapper over vlm.states: {"last": (N,37,2048), "mean": (N,37,2048)}. Same template and read-out as Part V."""
```

`scripts/run_qwen_states.py` writes `EMBEDDINGS_DIR / "qwen_states_qwen25_vl_3b.npz"` with keys:
- `words` (50, manifest order), `langs` (`en es fr ru ar ja zh`);
- `S0__pixels_{lang}`, `S1__pixels_{lang}`, `S2__pixels_{lang}` — (50, D);
- `S0__photo`, `S1__photo`, `S2__photo` — (50, D), mean over each concept's 20 photos of the pooled vector;
- `last__pixels_{lang}`, `mean__pixels_{lang}`, `last__text_{lang}`, `last__photo`, `mean__photo` — (50, 37, 2048),
  names exactly as in Part V's `vlm_qwen25_vl_3b.npz`.
It also writes `CORE_DIR / "qwen_states_meta.json"` (committed): model id, template, keys with shapes, git
commit, sha256 of the npz. Changing any name or shape after merge needs a new ADR in both ledgers.

## Non-negotiables
- LM arrays come from `VLM.states` unchanged (Part V's code path), FILLER slot for `pixels` and `photo`,
  the typed word for `text` with a blank image — exactly as `scripts/run_vlm.py` builds them.
- Vision stages: forward hooks on `visual.patch_embed` (S0) and on `visual` (`last_hidden_state` = S1,
  `pooler_output` = S2); call `vlm.model.model.visual(pixel_values, grid_thw=image_grid_thw)` only.
- Pool per image: S0/S1 over the image's 256 patch rows, S2 over its 64 merged rows. **Trap:** S0/S1 rows
  are in window-attention order (`get_vision_window_index`, modeling file :441), S2 is re-ordered back
  (:479-480). Assert in code that each image's rows stay inside its own contiguous slice; the mean is
  then order-free.
- Never import from `src/vlm_stages.py` or other qwen-lora files (they come later and depend on this).
- One Qwen job at a time on the machine (~15 GB float32).

## Context (anchors)
- `src/vlm.py` — `VLM.__init__` :74 (model, processor, hooks on LM layers), `VLM._inputs` :102
  (`pixel_values`, `image_grid_thw`), `VLM.states` :109, `layer_rows` :49, `blank_images` :33, `FILLER` :27.
- `scripts/run_vlm.py` — how word images (`render_words`), typed slots and photos (`load_photos`) are built;
  npz key names (`key_of` :41).
- `transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py` (transformers 5.23): vision forward :440-485.
- `results/<user>/core/vlm_layers.csv` (committed) — Part V reference for the reproduction check.

## Files touched
- `src/qwen_states.py` — create
- `scripts/run_qwen_states.py` — create (`--smoke`: 3 concepts, writes nothing)
- `tests/test_qwen_states.py` — create
- `results/<user>/core/qwen_states_meta.json` — create
- `results/<user>/embeddings/qwen_states_qwen25_vl_3b.npz` — create (gitignored)

## Steps
- [x] Write `src/qwen_states.py` to the frozen interface.
- [x] Tests (tiny random `Qwen2_5_VLConfig`, no download): (1) pooled shapes per stage; (2) one image alone
      gives the same vectors as inside a batch of two (no cross-image mixing); (3) the slice check raises on
      a hand-made permutation that crosses images (negative case); (4) `lm_states` returns exactly what
      `vlm.states` returns.
- [x] `--smoke`, then the full run (7 languages × 50 word images, 7 × 50 typed words, 1,000 photos; LM pass
      for all, vision pass for word images and photos; about 1.5–2 h on the Mac). Run in the background.
- [x] Reproduction check (Verification): scoring `last__pixels_{lang}` vs `last__photo` with `layer_rows`
      gives the committed `vlm_layers.csv` `pixels_photo` / `last` rows for en, es, ru, zh.
- [ ] Write `qwen_states_meta.json` with the sha256; put the npz on the team drive and write its path in
      `## Notes`.
- [ ] Open a PR and get it merged to `main`, then tell Uffe (qwen-lora Q15 is waiting) and update the
      "Blocked by other ledgers" lines in `.ledgers/qwen-lora-1-gate/STATE.md` (C11 done).
- [x] Hygiene: check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged). (Done for the
      code commit; do it again for the meta-json commit after the run.)

## Definition of done
- npz has all keys above for 7 languages; meta json committed; Part V rows reproduced to 1e-9.
- Merged to `main`, so Q15 and Q16 can import it.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import json, numpy as np, pandas as pd
from src.config import CORE_DIR, EMBEDDINGS_DIR
from src.vlm import layer_rows
z = np.load(EMBEDDINGS_DIR / "qwen_states_qwen25_vl_3b.npz")
langs = ["en", "es", "fr", "ru", "ar", "ja", "zh"]
for l in langs:
    for k in (f"S0__pixels_{l}", f"S1__pixels_{l}", f"S2__pixels_{l}", f"last__pixels_{l}", f"last__text_{l}"):
        assert k in z.files, k
assert z["S1__pixels_en"].shape == (50, 1280) and z["S2__pixels_en"].shape == (50, 2048)
assert z["last__pixels_en"].shape == (50, 37, 2048)
ref = pd.read_csv(CORE_DIR / "vlm_layers.csv")
ref = ref[(ref.readout == "last") & (ref.pair == "pixels_photo")]
for l in ("en", "es", "ru", "zh"):
    rows = pd.DataFrame(layer_rows(z[f"last__pixels_{l}"], z["last__photo"]))
    r = ref[ref.lang == l].sort_values("layer")
    assert np.allclose(rows.top1.to_numpy(), r.top1.to_numpy(), equal_nan=True), l
meta = json.load(open(CORE_DIR / "qwen_states_meta.json"))
assert "sha256" in meta
print("C11 ok:", len(z.files), "arrays; Part V reproduced for en, es, ru, zh")
EOF
```

Expected: tests pass; `C11 ok: … arrays; Part V reproduced for en, es, ru, zh`.

## Notes

- 2026-11-25 (Kenji's session, lane C): code and tests done, not run. Kenji decided the run happens on
  Ahmet's Mac (Qwen is not in the HF cache on Kenji's Mac, and float32 needs about 15 GB of its 18 GB).
- Installed here: transformers 5.24.1, torch 2.15.0. Re-anchored in
  `transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py` (5.24.1): vision forward :430-489;
  `patch_embed` :456 returns `(N*256, 1280)` rows in the processor's order; the window reorder
  (`permute_input_for_window_attn` :422, applied :459) comes after it; blocks :466; `reverse_indices` :482,
  merger :483, reorder back :484; returns `BaseModelOutputWithPooling(last_hidden_state=<block output, window
  order>, pooler_output=<merger output, processor order>)` :486-488. The window index is
  `transformers.vision_utils.get_vision_window_index` (vision_utils.py:130), offset per image (:180, :183).
- Definitions hold as written: S0 = forward hook on `visual.patch_embed`, S1 = `last_hidden_state` and S2 =
  `pooler_output` from a forward hook on `visual` (also accepts a tuple, for `return_dict=False`). Hooks are
  added per call and removed in `finally`, so the VLM object is left as it was.
- Correction to the trap note above: in 5.24.1 only S1 is in window order. S0 is captured before the reorder
  and S2 after it is undone. `vision_states` rebuilds S1's row order with the same window-index function as
  the forward pass (`window_order`) and `check_own_slices` raises unless every image's 256 rows come from
  its own slice; then the mean per slice is taken. Older transformers without `vision_utils`: falls back to
  `visual.get_window_index` (untested here).
- Pixel inputs: `vlm.processor.image_processor(images=pil, return_tensors="pt")`. `VLM._inputs` passes the
  same image kwargs (`padding=True` is a text kwarg; the processor sets no image defaults), so the vision
  pass sees Part V's `pixel_values`. `--smoke` checks this on the real processor (gap must be 0) and checks
  pooled S2 against the mean of `get_image_features` (the image tokens the LM gets; gap must be < 1e-4).
- Non-flash vision attention runs each `cu_seqlens` chunk separately (modeling :316), so images in one batch
  do not attend to each other; test (2) confirms it on the tiny model.
- LM arrays: `lm_states` calls `vlm.states(images, slots)` with its default batch size. The script's
  `extract` makes the same `states` calls as `scripts/run_vlm.py` `extract` (per language: word images with
  FILLER, then blank images with the typed words; then all 1,000 photos in one call), so batches match
  Part V. `mean__text_{lang}` comes from the same call (ADR-XL12).
- npz: 56 arrays (`words`, `langs`, 24 vision, 30 LM), about 455 MB uncompressed (`np.savez`, as Part V).
  The script writes `qwen_states_meta.json` itself after a full run: model, template, filler, image tokens,
  langs, stages, read-outs, keys with shapes, `git describe --always --dirty` commit, sha256, device,
  transformers and torch versions.
- Tests (`tests/test_qwen_states.py`, 6, about 4 s, offline): (1) shapes per stage, and S0/S1/S2 equal the
  patch embeddings / block output put back in order / `get_image_features` mean; hooks removed; (2) one image
  alone = same image in a batch of two, and batch size 2 vs 16 give the same vectors; (3) `window_order` is
  the reorder the forward applies before block 0, the real order passes `check_own_slices`, a hand-made swap
  across images and a non-permutation raise; (4) `lm_states` returns `vlm.states`' arrays unchanged; plus
  the script's `extract` writes exactly the frozen key list (with `mean__text_*`), and the smoke checks pass
  on a working model.

### Run on Ahmet's Mac

Use a checkout that contains the C11 commit (`crosslang-cosine` after the controller's merge, or `main`
after the PR). Run from a clean tree so the meta's `git_commit` has no `-dirty`. No other Qwen job may run
at the same time (about 15 GB in float32), and not the unCLIP decode either.
The script stops before rendering if Pillow has no raqm (without it Arabic renders left to right, unjoined;
Kenji's Mac lacks it), and the meta records `raqm` (its version).

```bash
.venv/bin/python -c "from src.config import CORE_DIR; print(CORE_DIR)"   # must be results/ahmetsukrukilic/core
.venv/bin/python -m pytest -q tests
.venv/bin/python -m scripts.run_qwen_states --smoke                    # a few minutes, writes nothing
nohup .venv/bin/python -m scripts.run_qwen_states > qwen_states.log 2>&1 &   # about 1.5-2 h; in Claude Code use run_in_background
```

Then run this file's Verification command.

What to check:
- Smoke: the template equals `vlm_meta.json`'s; 64 image tokens; 37 layers;
  `pixel_values vs Part V inputs: max gap 0.00e+00`; S2 gap below 1e-4; `S0__pixels_en` and `S1__pixels_en`
  `[3, 1280]`, `S2__pixels_en` and `S2__photo` `[3, 2048]`, `last__pixels_en` and `mean__text_zh`
  `[3, 37, 2048]`; `smoke test passed`.
- Full run: the log shows `en: done` ... `zh: done`, then `56 arrays, 50 concepts` and the sha256; both
  `embeddings/qwen_states_qwen25_vl_3b.npz` and `core/qwen_states_meta.json` exist; the meta's
  `transformers` version is recorded.
- Verification prints `C11 ok: 56 arrays; Part V reproduced for en, es, ru, zh`. The reference is the
  committed `results/ahmetsukrukilic/core/vlm_layers.csv`, made on the same Mac (MPS); if a row differs,
  look at that row before calling it a bug.
- Then: commit only `results/ahmetsukrukilic/core/qwen_states_meta.json` (never the npz), put the npz on
  the team drive, write its path here, and tick the run, reproduction and meta steps.
- 2026-11-26 — Run on Ahmet's Mac 2026-11-26, outputs under `results/k3ngi-b/` (owner decision: keep all crosslang outputs in Kenji's folder; `RESULTS_USER=k3ngi-b`). Smoke passed in 43 s (pixel_values gap 0.00e+00, S2 gap 0.00e+00, all shapes as
  listed). Full run 692 s (12 min, not 1.5–2 h) from clean commit 9a172f4; MPS, transformers 5.23.0, raqm
  0.11.0. Wrote `results/k3ngi-b/embeddings/qwen_states_qwen25_vl_3b.npz` (462 MB, gitignored, sha256
  `88f01951cbed3a76b3eef46d47571f185f4a21d2a7503abbac8a1b5a1238a38b`) and `results/k3ngi-b/core/qwen_states_meta.json`
  (committed instead of the `ahmetsukrukilic` path above, by the same owner decision).
- Verification passed with `vlm_layers.csv` read from `results/ahmetsukrukilic/core/`:
  `C11 ok: 56 arrays; Part V reproduced for en, es, ru, zh`. Tests: 80 passed.
- Open: meta step's team-drive upload (path to write here), and the PR to `main` + telling Uffe. Consumers
  on another results folder need `RESULTS_USER=k3ngi-b` or a copy of the npz in their own `embeddings/`.
