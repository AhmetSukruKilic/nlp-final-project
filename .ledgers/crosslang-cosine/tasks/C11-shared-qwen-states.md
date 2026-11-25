# C11 — Shared Qwen embedding extraction (all stages, 7 languages)
REPO: this · Depends: — · Status: todo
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
- [ ] Write `src/qwen_states.py` to the frozen interface.
- [ ] Tests (tiny random `Qwen2_5_VLConfig`, no download): (1) pooled shapes per stage; (2) one image alone
      gives the same vectors as inside a batch of two (no cross-image mixing); (3) the slice check raises on
      a hand-made permutation that crosses images (negative case); (4) `lm_states` returns exactly what
      `vlm.states` returns.
- [ ] `--smoke`, then the full run (7 languages × 50 word images, 7 × 50 typed words, 1,000 photos; LM pass
      for all, vision pass for word images and photos; about 1.5–2 h on the Mac). Run in the background.
- [ ] Reproduction check (Verification): scoring `last__pixels_{lang}` vs `last__photo` with `layer_rows`
      gives the committed `vlm_layers.csv` `pixels_photo` / `last` rows for en, es, ru, zh.
- [ ] Write `qwen_states_meta.json` with the sha256; put the npz on the team drive and write its path in
      `## Notes`.
- [ ] Open a PR and get it merged to `main`, then tell Uffe (qwen-lora Q15 is waiting) and update the
      "Blocked by other ledgers" lines in `.ledgers/qwen-lora-1-gate/STATE.md` (C11 done).
- [ ] Hygiene: check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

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
