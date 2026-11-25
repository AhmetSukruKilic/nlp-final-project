# C08 — Image generator: draw, re-encode and label 400 pictures
REPO: this · Depends: C07; owner confirms ADR-XL07 · Status: blocked
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think
> i meant actually cos ledger for output of different language's same meaning words
> if i pick 1 i create a ledger for all both text generation (embed->text gwen 2.5) and photo generation (embed->photo unclip)

Does unCLIP draw the same thing for the seven language versions of a concept? Draw all 50 concepts × 7
languages plus the 50 photo means (ADR-XL06), re-encode each picture with the decoder's own CLIP
ViT-L/14 image encoder, and score the re-encodings with the same metric. Also: does ConvNeXt-Tiny give
the same label to the pictures of two languages? Inference only; no post-training of anything
(`docs/diffusion-decode.md`). Blocked until the owner confirms ADR-XL07.

## Before / After

| | Today | After this task |
|---|---|---|
| "Does the picture drawn from perro look like the one drawn from 狗?" | 8 pilot concepts, 4 languages, judged by eye | `crosslang_pictures.csv` rows `stage=picture`: cosine and rank-1 of the re-encoded pictures, all 42 ordered pairs |
| "Same label from the classifier?" | Not compared across languages | `crosslang_label_agreement.csv`: per pair, same label among the 50, chance, p, both correct |
| Word pictures against photo-mean pictures | Pilot only | rows `stage=picture, lang_b=photo`, one per language |
| Where agreement is lost | Unknown | `dino` → `bridge` → `picture` rows side by side (C07 + this) |
| A sheet to look at | Pilot sheet (8 × 5) | `crosslang_pictures_dinov3_h.jpg`: 50 rows × 8 columns (photo + 7 languages), decoded pictures only |

**Unchanged on purpose:** `scripts/generate.py`, `scripts/nn_decode.py`, `scripts/nn_decode_figures.py`,
`src/decode_eval.py`, the pilot JPEGs and CSVs, the bridge cache; C07's `dino` and `bridge` rows.

## Non-negotiables
- Do not start before the owner has confirmed ADR-XL07 (recorded as an appended ADR and in SPEC X by C01).
- Machine: no Qwen job and no `nn_decode` run at the same time. Full run in the background (about
  400 × 11 s ≈ 75 minutes, plus decoder loads and labelling); wait for the notification.
- Draw exactly the vectors C07 saved: the `todo` list is `(cond, word, direction)` with the same
  directions as C07, passed to `nn_decode.draw_missing(todo, root, args, bridge, device)` with
  `root = CORE_DIR / "generated" / "dinov3_h" / "nn_decode"` and `args =
  argparse.Namespace(redraw=False, steps=20, size=512)`; `cond` = the language code or `"photo"`.
  Pictures already in that folder are reused (Uffe's cache layout).
- Re-encode: `pipe = load_decoder(device)`; `decoder_embed(pipe, np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths]))`
  → (400, 768). Labels: `nn_decode.label_pictures(paths, tested, device)` (`label50` = index among the 50).
- Label correctness: `label50 == concept index`. Agreement: `agreement_rows({lang: label50}, correct)`.
- Sanity check, not data: for the 40 pilot JPEGs (`generated/dinov3_h/{photo,en,es,ru,zh}/<word>.jpg`),
  the cosine between the JPEG's re-encoding and the matching new PNG's. Expected above 0.9; report the
  minimum and mean in Notes.
- Commit (ADR-XL08, proposed): CSVs, heatmaps, the contact sheet. Do not stage the PNGs under
  `generated/dinov3_h/nn_decode/` unless the owner has said otherwise.

## Context (anchors)
- `scripts/nn_decode.py` — `picture_path` :75, `draw_missing` :79-95 (needs `.redraw`, `.steps`, `.size`;
  deletes its pipe afterwards), `label_pictures` :98, picture root :185.
- `scripts/generate.py` — `load_decoder` :47, `decoder_embed` :59, `contact_sheet(words, columns, hit)` :146
  (columns = {name: [PIL images]}, hit = {name: bool array} draws a green frame).
- `scripts/run_crosslang_pictures.py` (C07) — add `--stage picture` and `--smoke` (3 concepts, English
  and photo only, drawn into the same cache folder so the full run reuses them; writes no CSV).
- `EMBEDDINGS_DIR / "crosslang_bridge_dinov3_h.npz"` (C07).

## Files touched
- `scripts/run_crosslang_pictures.py` — edit (`--stage picture`, `--smoke`)
- `results/<user>/core/crosslang_pictures.csv` — regenerated (+ 42 + 7 `picture` rows)
- `results/<user>/core/crosslang_pictures_lookalike.csv` — regenerated (+ `picture` rows)
- `results/<user>/core/crosslang_picture_labels.csv` — create (`cond, word, picture, label50, decoded_as,
  correct, imagenet_top1`)
- `results/<user>/core/crosslang_label_agreement.csv` — create (`lang_a, lang_b, n, same, ci_low, ci_high,
  chance_same, p, both_correct`)
- `results/<user>/core/crosslang/heatmap_picture_dinov3_h_pixels_picture.png` — create
- `results/<user>/core/crosslang_pictures_dinov3_h.jpg` — create (contact sheet, decoded pictures only)
- `results/<user>/core/generated/dinov3_h/nn_decode/{photo,en,es,fr,ru,ar,ja,zh}/<word>.png` — create
  (~400 files; not staged, ADR-XL08)
- `results/<user>/embeddings/crosslang_pictures_dinov3_h.npz` — create (gitignored; re-encodings)

## Steps
- [ ] Confirm ADR-XL07 is confirmed in `DECISIONS.md`; flip this row to `in_progress`.
- [ ] Add `--stage picture` and `--smoke`; run `--smoke` (6 pictures, about 1 minute after the decoder loads).
- [ ] Full run in the background; note the wall time and how many pictures were reused.
- [ ] Re-encode, label, score; write the CSVs, heatmap and contact sheet; the pilot JPEG sanity check.
- [ ] Open the heatmap and the contact sheet with Read; run the `verify-experiment` skill.
- [ ] `git status --porcelain`: stage only the files listed above except the PNGs and the npz.
- [ ] Notes: per group mean top1 at `dino`, `bridge`, `picture`; label agreement for the clean pairs vs
      chance; the photo-reference rows; whether pictures collapse onto a few labels (`cos_diff` high,
      few distinct `label50`).

## Definition of done
- 400 PNGs on disk; `picture` stage has 42 + 7 rows; 21 label-agreement rows; contact sheet exists.
- No PNG and no npz staged.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
root = CORE_DIR / "generated" / "dinov3_h" / "nn_decode"
n_png = sum(1 for c in ("photo", "en", "es", "fr", "ru", "ar", "ja", "zh") for _ in (root / c).glob("*.png"))
assert n_png >= 400, n_png
p = pd.read_csv(CORE_DIR / "crosslang_pictures.csv")
assert len(p[p.stage == "picture"]) == 42 + 7 and len(p) == 3 * (42 + 7)
lab = pd.read_csv(CORE_DIR / "crosslang_picture_labels.csv")
assert len(lab) == 400
a = pd.read_csv(CORE_DIR / "crosslang_label_agreement.csv")
assert len(a) == 21
assert (CORE_DIR / "crosslang_pictures_dinov3_h.jpg").exists()
print(p[p.lang_b != "photo"].groupby("stage").top1.mean().round(3))
print(a[["lang_a", "lang_b", "same", "chance_same", "both_correct"]].round(2).to_string(index=False))
EOF
git status --porcelain | grep -E 'generated/.*\.png$|\.npz$' | grep -v '^??' && echo "STAGED PNG/NPZ: unstage them" || echo "no PNG or npz staged"
```

Expected: tests pass; mean rank-1 for `dino`, `bridge`, `picture`; a 21-row label table; "no PNG or npz staged".

## Notes
