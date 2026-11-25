"""Qwen2.5-VL-3B embeddings at every stage, 7 languages, shared by the crosslang and qwen-lora ledgers (C11).

    python -m scripts.run_qwen_states --smoke   # 3 concepts, 2 photos each: checks shapes and hooks, writes nothing
    python -m scripts.run_qwen_states           # 50 concepts, 7 languages: word images, typed words, 1,000 photos

Vision stages (S0, S1, S2) are defined in src/qwen_states.py; LM layers, template and read-outs in src/vlm.py,
built exactly as scripts/run_vlm.py builds them. Needs data/photos and data/fonts, as run_core, and Pillow
with raqm (Arabic letters are joined and set right to left only with raqm; the script refuses to run without).
Writes results/<user>/embeddings/qwen_states_qwen25_vl_3b.npz (not committed) and
results/<user>/core/qwen_states_meta.json (model, template, keys with shapes, git commit, sha256 of the npz).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time

import numpy as np
from PIL import features

from scripts.run_core import load_photos
from src.concepts import load_translations
from src.config import CORE_DIR, EMBEDDINGS_DIR, PHOTO_MANIFEST, ROOT
from src.qwen_states import VISION_STAGES, lm_states, vision_states
from src.render import render_words
from src.vlm import FILLER, READOUTS, VLM, VLM_ID, VLM_KEY, blank_images

LANGS = ("en", "es", "fr", "ru", "ar", "ja", "zh")
NPZ = f"qwen_states_{VLM_KEY}.npz"


def per_concept(X: np.ndarray, sizes: list[int]) -> np.ndarray:
    """Mean over each concept's photos, as in Part I and Part V."""
    bounds = np.cumsum([0, *sizes])
    return np.stack([X[a:b].mean(axis=0) for a, b in zip(bounds[:-1], bounds[1:])])


def extract(vlm: VLM, labels: dict[str, list[str]], word_images: dict[str, np.ndarray],
            photos: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Every array of the npz except words and langs. LM calls match scripts/run_vlm.py extract one for one."""
    n = len(photos)
    H = {}
    for lang in LANGS:
        for route, images, slots in (("pixels", word_images[lang], [FILLER] * n),
                                     ("text", blank_images(n), labels[lang])):
            states = lm_states(vlm, images, slots)
            for r in READOUTS:
                H[f"{r}__{route}_{lang}"] = states[r]
        for stage, X in vision_states(vlm, word_images[lang]).items():
            H[f"{stage}__pixels_{lang}"] = X
        print(f"{lang}: done", flush=True)
    sizes = [len(p) for p in photos]
    every_photo = np.concatenate(photos)
    states = lm_states(vlm, every_photo, [FILLER] * len(every_photo))
    for r in READOUTS:
        H[f"{r}__photo"] = per_concept(states[r], sizes)
    for stage, X in vision_states(vlm, every_photo).items():
        H[f"{stage}__photo"] = per_concept(X, sizes)
    return H


def hook_gaps(vlm: VLM, images: np.ndarray) -> dict[str, float]:
    """Smoke checks on the real model, largest absolute gaps: the vision pass gets the same pixel_values as
    Part V's inputs, and pooled S2 is the mean of the image tokens the LM receives (get_image_features)."""
    import torch
    from PIL import Image

    inputs = vlm.processor.image_processor(images=[Image.fromarray(im) for im in images],
                                           return_tensors="pt").to(vlm.device)
    part_v = vlm._inputs(images, [FILLER] * len(images))
    with torch.no_grad():
        feats = vlm.model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
    pieces = feats.pooler_output if hasattr(feats, "pooler_output") else feats
    tokens = np.stack([p.mean(dim=0).float().cpu().numpy() for p in pieces])
    return {"pixel_values": float((inputs["pixel_values"] - part_v["pixel_values"]).abs().max()),
            "S2": float(np.abs(vision_states(vlm, images)["S2"] - tokens).max())}


def require_raqm() -> None:
    """Stop before rendering if Pillow lays out text without raqm: Arabic would come out left to right with
    unjoined letters, and the arrays would be wrong without any error."""
    if not features.check("raqm"):
        sys.exit("Pillow has no raqm layout, so Arabic and other complex scripts render wrongly. Install it "
                 "(macOS: brew install fribidi, then reinstall Pillow if needed) and check with: "
                 "python -c \"from PIL import features; print(features.check('raqm'))\"")


def git_commit() -> str:
    return subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=ROOT,
                          capture_output=True, text=True, check=False).stdout.strip()


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="3 concepts, 2 photos each; prints checks, writes nothing")
    args = ap.parse_args()
    require_raqm()
    t0 = time.time()

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    concepts = manifest["concepts"]
    photos = load_photos(manifest)
    if args.smoke:
        concepts, photos = concepts[:3], [p[:2] for p in photos[:3]]
    words = [c["word"] for c in concepts]
    labels = {}
    for lang in LANGS:
        tr = load_translations(lang)
        labels[lang] = [tr[w] for w in words]
    word_images = {lang: render_words(labels[lang], lang) for lang in LANGS}

    vlm = VLM()
    print(f"loaded {VLM_ID} on {vlm.device}: {time.time() - t0:.0f} s", flush=True)
    template = vlm.prompt("{slot}")
    n_image_tokens = vlm.image_token_count()
    print(f"template: {template!r}")
    print(f"image tokens per image: {n_image_tokens}; layers (with embeddings): {vlm.n_layers}")

    t1 = time.time()
    H = extract(vlm, labels, word_images, photos)
    n_lm = len(LANGS) * 2 * len(words) + sum(len(p) for p in photos)
    n_vision = len(LANGS) * len(words) + sum(len(p) for p in photos)
    print(f"states: {time.time() - t1:.0f} s for {n_lm} LM inputs and {n_vision} vision inputs", flush=True)
    expected = {f"{s}__pixels_{lang}" for s in VISION_STAGES for lang in LANGS} | {f"{s}__photo" for s in VISION_STAGES}
    expected |= {f"{r}__{route}_{lang}" for r in READOUTS for route in ("pixels", "text") for lang in LANGS}
    expected |= {f"{r}__photo" for r in READOUTS}
    if set(H) != expected:
        raise RuntimeError(f"keys differ: missing {sorted(expected - set(H))}, extra {sorted(set(H) - expected)}")
    lm_shape = H["last__photo"].shape
    bad = [k for k, v in H.items() if len(v) != len(words) or not np.isfinite(v).all()]
    bad += [k for k in H if k.split("__")[0] in READOUTS and (H[k].shape != lm_shape or lm_shape[1] != vlm.n_layers)]
    bad += [k for k in H if k.split("__")[0] in VISION_STAGES and H[k].ndim != 2]
    if bad:
        raise RuntimeError(f"bad arrays: {sorted(set(bad))}")
    shapes = {k: list(H[k].shape) for k in sorted(H)}

    if args.smoke:
        gaps = hook_gaps(vlm, word_images["en"])
        print(f"pixel_values vs Part V inputs: max gap {gaps['pixel_values']:.2e}; "
              f"S2 vs image tokens the LM receives: max gap {gaps['S2']:.2e}")
        if gaps["pixel_values"] > 0 or gaps["S2"] > 1e-4:
            raise RuntimeError("vision pass does not match the model's own image path; check the hooks")
        for k in ("S0__pixels_en", "S1__pixels_en", "S2__pixels_en", "S2__photo", "last__pixels_en", "mean__text_zh"):
            print(f"{k}: {shapes[k]}")
        print(f"{len(H)} arrays, all finite. smoke test passed in {time.time() - t0:.0f} s; nothing written")
        return

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    CORE_DIR.mkdir(parents=True, exist_ok=True)
    cache = EMBEDDINGS_DIR / NPZ
    np.savez(cache, words=words, langs=list(LANGS), **H)

    import torch
    import transformers

    meta = {"model": VLM_ID, "key": VLM_KEY, "file": NPZ, "sha256": sha256(cache), "git_commit": git_commit(),
            "template": template, "filler": FILLER, "image_tokens": n_image_tokens, "n": len(words),
            "langs": list(LANGS), "vision_stages": list(VISION_STAGES), "readouts": list(READOUTS),
            "photos_per_concept": manifest["photos_per_concept"], "device": str(vlm.device),
            "transformers": transformers.__version__, "torch": torch.__version__, "raqm": features.version("raqm"),
            "keys": {"words": [len(words)], "langs": [len(LANGS)], **shapes}}
    (CORE_DIR / "qwen_states_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"{len(H) + 2} arrays, {len(words)} concepts, {time.time() - t0:.0f} s total")
    print(f"wrote {cache} (sha256 {meta['sha256']}) and {CORE_DIR / 'qwen_states_meta.json'}")


if __name__ == "__main__":
    main()
