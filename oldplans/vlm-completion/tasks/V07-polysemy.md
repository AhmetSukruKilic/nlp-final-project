# V07 — Polysemy mini-test
REPO: this · Depends: V01 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: `SPEC.md` "Polysemy mini-test (small, for the report)" (:309-314), with the details V01 wrote
from ADR-VC08/09. Output `polysemy.csv` (`model, word, sense, rank, cosine` + `imagenet_index,
n_candidates`).

Lecture 8.1: one static vector per word cannot separate senses. For crane, tank and pitcher, which sense's
photos is the word image (and, in the VLM, the typed word) nearest to? Write-up is V08.

## Before / After

| | Today | After this task |
|---|---|---|
| "Is the image of 'crane' nearer the bird or the machine?" | not measured | `polysemy.csv`: rank among 56 photo means and centered cosine, per model and sense |
| Models compared | — | DINOv3-H, CLIP-B/16, Qwen `pixels` and `text` routes (layer 36, last token) |
| Which of SPEC's six words are testable | SPEC lists six | three; mouse, bat, nail have no second-sense photos in ImageNet (ADR-VC08) |

**Unchanged on purpose:** every Part I and Part V cache and CSV (read only), `data/photos/`, the manifest,
`src/compare.py`.

## Non-negotiables
- SPEC must already contain the V01 polysemy details (`grep -c ballplayer SPEC.md` ≥ 1). If not, stop.
- Sense photos stay in memory: never saved under `data/` or `results/` (no contact sheet; if one is wanted,
  it goes to `CORE_DIR / "nearest"`).
- Assert the parquet names before use: 134 == `crane`, 517 == `crane2`, 639 == `maillot, tank suit`,
  725 == `pitcher, ewer`, 847 starts with `tank, army tank`, 981 == `ballplayer, baseball player`; and that
  none of the six indices is a manifest concept.
- Do not run while qwen-lora Q02 is rewriting `vlm_qwen25_vl_3b.npz`.

## Context (anchors)
- `scripts/fetch_photos.py` :28-32 (download/open parquet, names, labels), :39-40 (first 20 rows of a class
  in file order), :51-67 (read row groups, decode `image` bytes, center crop 224 of 256). Copy the logic into
  a loader function in the new script; do not edit `fetch_photos.py`.
- `src/config.py` — `IMAGENET_REPO` :43, `IMAGENET_VAL_FILES` :44, `DOWNLOAD_DIR` :40, `PHOTOS_PER_CONCEPT` :45,
  `IMG_SIZE` :47, `EMBEDDINGS_DIR` :31, `CORE_DIR` :30.
- `src/embed.py` — `load_encoder("dinov3_h" | "clip_b16")` :68.
- Part I caches `EMBEDDINGS_DIR / "core_<model>.npz"`: keys `words`, `photo` (50, D), `en` (50, D)
  (`scripts/run_core.py` :117-128). Check `words` equals the manifest order.
- Part V cache `EMBEDDINGS_DIR / "vlm_qwen25_vl_3b.npz"`: `words`, `last__photo`, `last__pixels_en`,
  `last__text_en`, each (50, 37, 2048); use `[:, -1]` (layer 36).
- `src/vlm.py` — `VLM`, `states` :109, `FILLER` :27, `blank_images` :33. `src/render.py` — `render_words` :32.
- `src/compare.py` — `center` :8; `cross_cosine` :12 needs equal shapes, so write a centered cosine for
  (53, D) vs (56, D) in `src/polysemy.py`.

## Files touched
- `src/polysemy.py` — create (`SENSES`, `centered_cosine(Q, C)`, `sense_rows(...)`)
- `tests/test_polysemy.py` — create
- `scripts/run_polysemy.py` — create
- `results/<user>/core/polysemy.csv` — create

## Steps
- [ ] `src/polysemy.py`: `SENSES = {"crane": (("bird", 134), ("machine", 517)), "tank": (("army tank", 847),
      ("tank suit", 639)), "pitcher": (("jug", 725), ("baseball player", 981))}`; `centered_cosine(Q, C)`
      (each set minus its own mean, rows normalized, `Q @ C.T`); `sense_rows(model, Q, C, query_words,
      cand_keys)` → one dict per (test word, its two senses): `rank` = 1 + #candidates with higher cosine.
- [ ] Tests: hand-built Q, C where a query equals one candidate up to noise → that candidate rank 1;
      ranks are 1..56 and consistent with cosine order; centering removes a constant offset (adding a
      constant to all C leaves ranks unchanged); unequal set sizes work.
- [ ] `scripts/run_polysemy.py` (docstring as `run_conflict.py` :1-11; `--smoke` = DINOv3-H only, prints,
      writes nothing): load the 6 x 20 sense photos; per model build Q = [50 Part I English vectors] + [3 test
      word vectors] and C = [50 Part I photo means] + [6 sense means]; Part I/Part V vectors from caches,
      new vectors from the encoder / `VLM.states(...)["last"][:, -1]` (word images with `FILLER`; blank image
      with the typed word; photos with `FILLER`, then mean over 20).
- [ ] Write `polysemy.csv` (`model, word, sense, imagenet_index, rank, cosine, n_candidates`), 4 models x 3 words
      x 2 senses = 24 rows.
- [ ] Sanity (DINOv3-H and CLIP): count the 50 Part I English words whose own photo mean is rank 1 among
      the 56 candidates, and compare with `metrics.csv` (`pair = en_photo`, `variant = centered`, `top1` x 50).
      They should be close (6 extra candidates, slightly different centering); a gap of more than 3 words
      means the vectors or their order are wrong. Write both counts in Notes.
- [ ] Run `verify-experiment`, then check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- 24 rows; each word has both senses for each of the four models; ranks in 1..56.
- No photo or photo-derived image written.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
d = pd.read_csv(CORE_DIR / "polysemy.csv")
for c in ["model", "word", "sense", "rank", "cosine", "imagenet_index", "n_candidates"]:
    assert c in d.columns, c
assert len(d) == 24 and set(d.word) == {"crane", "tank", "pitcher"}
assert set(d.model) == {"dinov3_h", "clip_b16", "qwen25_vl_3b_pixels", "qwen25_vl_3b_text"}
assert set(d.imagenet_index) == {134, 517, 847, 639, 725, 981}
assert d["rank"].between(1, 56).all() and (d.n_candidates == 56).all() and d.cosine.between(-1, 1).all()
print(d.pivot_table(index=["word", "sense"], columns="model", values="rank").to_string())
EOF
git status --porcelain | grep -iE "\.(png|jpg|jpeg)$" && echo "UNEXPECTED image files" || echo "no new images"
```

Expected: tests pass, a 6 x 4 rank table, `no new images`.

## Notes
