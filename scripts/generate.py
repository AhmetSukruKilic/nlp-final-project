"""Turn word-image embeddings into pictures with an off-the-shelf diffusion decoder.

    python -m scripts.generate [--model dinov3_h] [--langs en es ru zh] [--words ant fly ...] [--steps 20]

How it works
1. Decoder: Stable unCLIP (small), a diffusion model that draws an image from a CLIP ViT-L/14 image
   embedding. It is used as is; nothing in it is trained here.
2. Bridge: a linear map (ridge regression) from our model's embedding space to the decoder's embedding
   space, fitted on photos only: TRAIN_PER_CLASS validation photos from each of the ImageNet classes that
   are NOT among the tested concepts. The map never sees a word image or a tested class.
3. For each tested word: take its word-image embedding, subtract the mean word embedding of its language
   (removes "this is text on white"), rescale to the length of a typical centered photo embedding, pass
   it through the bridge, and let the decoder draw it.
4. Conditions per concept: "photo" (the concept's mean photo embedding through the same bridge: what the
   pipeline can do at best) and one per language.
5. Scoring: an independent ImageNet classifier (ConvNeXt-Tiny, supervised, from timm) labels every
   generated image. top1_1000 / top5_1000: the right class among all 1,000. top1_50: among the tested 50.

Needs results/<user>/embeddings/core_<model>.npz (python -m scripts.run_core) and about 7 GB of downloads
on first use. Writes results/<user>/core/generated_<model>.csv, generated_<model>_summary.csv,
generated_<model>.jpg (contact sheet) and results/<user>/core/generated/<model>/ (single images, gitignored).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from scripts.seed_check import read_photos
from src.concepts import load_class_names
from src.config import CORE_DIR, EMBEDDINGS_DIR, FONTS, LANG_NAMES, MODELS, PHOTO_MANIFEST, SEED
from src.embed import load_encoder, pick_device

DECODER = "sd2-community/stable-diffusion-2-1-unclip-small"  # mirror of Stability's Stable unCLIP small
CLASSIFIER = "convnext_tiny.fb_in1k"
TRAIN_PER_CLASS = 5
RIDGE_LAMBDAS = (1e-1, 1e0, 1e1, 1e2, 1e3)
THUMB = 144


def load_decoder(device: str):
    from diffusers import StableUnCLIPImg2ImgPipeline
    from huggingface_hub import snapshot_download

    path = snapshot_download(DECODER, ignore_patterns=["*.bin", "*.png"])
    dtype = torch.float16 if device != "cpu" else torch.float32
    pipe = StableUnCLIPImg2ImgPipeline.from_pretrained(path, torch_dtype=dtype, use_safetensors=True).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def decoder_embed(pipe, images: np.ndarray, batch: int = 32) -> np.ndarray:
    """The decoder's own image embedding of each photo: (N,224,224,3) uint8 -> (N,768) float32."""
    out = []
    for i in range(0, len(images), batch):
        px = pipe.feature_extractor(images=list(images[i:i + batch]), return_tensors="pt").pixel_values
        out.append(pipe.image_encoder(px.to(pipe.device, pipe.image_encoder.dtype)).image_embeds.float().cpu().numpy())
    return np.concatenate(out)


def bridge_data(key: str, test_indices: set[int], device: str, force: bool) -> dict[str, np.ndarray]:
    """Embeddings of the bridge's training photos in both spaces: {"x": (n,D), "y": (n,768)}. Cached."""
    path = EMBEDDINGS_DIR / f"bridge_{key}.npz"
    if path.exists() and not force:
        z = np.load(path)
        return {k: z[k] for k in z.files}
    classes = [c["imagenet_index"] for c in load_class_names()]  # only used to know the tested ones exist
    train_classes = [i for i in range(1000) if i not in test_indices]
    assert not set(train_classes) & test_indices and set(classes) <= set(range(1000))
    photos = read_photos(train_classes, TRAIN_PER_CLASS)
    images = np.concatenate([photos[c] for c in train_classes])
    print(f"bridge: embedding {len(images)} photos from {len(train_classes)} untested classes", flush=True)
    enc = load_encoder(key, device)
    x = enc(images)
    del enc
    pipe = load_decoder(device)
    y = decoder_embed(pipe, images)
    del pipe
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, y=y)
    return {"x": x, "y": y}


def fit_bridge(x: np.ndarray, y: np.ndarray, seed: int = SEED) -> dict:
    """Ridge regression x -> y on centered data; lambda picked on a held-out 10%. Returns the map and its
    held-out quality (mean cosine between predicted and true centered decoder embeddings)."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    mx, my = x.mean(axis=0), y.mean(axis=0)
    sx = np.sqrt(((x - mx) ** 2).sum(axis=1).mean())  # typical length of a centered photo embedding
    X, Y = (x - mx) / sx, y - my
    order = np.random.default_rng(seed).permutation(len(X))
    val, tr = order[: len(X) // 10], order[len(X) // 10:]

    def solve(A, B, lam):
        return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)

    def quality(W):
        pred = X[val] @ W
        return float(np.mean((pred * Y[val]).sum(axis=1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(Y[val], axis=1))))

    scores = {lam: quality(solve(X[tr], Y[tr], lam)) for lam in RIDGE_LAMBDAS}
    lam = max(scores, key=scores.get)
    return {"W": solve(X, Y, lam), "mx": mx, "my": my, "sx": sx, "lambda": lam, "heldout_cosine": scores[lam],
            "y_centered_norm": float(np.linalg.norm(Y, axis=1).mean())}


def to_decoder_space(v: np.ndarray, b: dict) -> np.ndarray:
    """Centered source-space directions (n,D) -> decoder embeddings (n,768). Each direction is first scaled
    to unit length (= one typical photo), and the mapped vector is scaled to a typical decoder embedding."""
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    out = unit @ b["W"]
    out = out / np.linalg.norm(out, axis=1, keepdims=True) * b["y_centered_norm"]
    return (out + b["my"]).astype(np.float32)


@torch.no_grad()
def draw(pipe, embeds: np.ndarray, steps: int, size: int, seed: int) -> list[Image.Image]:
    images = []
    for e in embeds:
        emb = torch.from_numpy(e[None]).to(pipe.device, pipe.unet.dtype)
        gen = torch.Generator("cpu").manual_seed(seed)  # same starting noise for every image
        images.append(pipe(image_embeds=emb, prompt="", noise_level=0, num_inference_steps=steps,
                           height=size, width=size, generator=gen).images[0])
    return images


@torch.no_grad()
def classify(images: list[Image.Image], device: str) -> np.ndarray:
    """ImageNet-1k logits (N,1000) from a supervised classifier that shares nothing with the tested models."""
    import timm

    model = timm.create_model(CLASSIFIER, pretrained=True).eval().to(device)
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    out = [model(torch.stack([tf(im) for im in images[i:i + 32]]).to(device)).float().cpu().numpy()
           for i in range(0, len(images), 32)]
    return np.concatenate(out)


def contact_sheet(words: list[str], columns: dict[str, list[Image.Image]], hit: dict[str, np.ndarray]) -> Image.Image:
    font = ImageFont.truetype(str(FONTS["en"]), 15)
    left, top = 120, 26
    sheet = Image.new("RGB", (left + THUMB * len(columns), top + THUMB * len(words)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for j, (name, images) in enumerate(columns.items()):
        d.text((left + j * THUMB + 6, 4), name, fill=(0, 0, 0), font=font)
        for i, im in enumerate(images):
            t = im.resize((THUMB, THUMB), Image.LANCZOS)
            sheet.paste(t, (left + j * THUMB, top + i * THUMB))
            if hit[name][i]:
                x0, y0 = left + j * THUMB, top + i * THUMB
                d.rectangle((x0 + 1, y0 + 1, x0 + THUMB - 2, y0 + THUMB - 2), outline=(20, 150, 90), width=4)
    for i, w in enumerate(words):
        d.text((6, top + i * THUMB + THUMB // 2 - 9), w, fill=(0, 0, 0), font=font)
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov3_h", choices=list(MODELS))
    ap.add_argument("--langs", nargs="+", default=["en", "es", "ru", "zh"], choices=list(LANG_NAMES))
    ap.add_argument("--words", nargs="+", help="subset of the tested names (default: all)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--force", action="store_true", help="recompute the bridge's cached embeddings")
    args = ap.parse_args()
    t0 = time.time()
    device = pick_device()

    manifest = json.loads(PHOTO_MANIFEST.read_text())
    concepts = manifest["concepts"]
    core = np.load(EMBEDDINGS_DIR / f"core_{args.model}.npz")
    if list(core["words"]) != [c["word"] for c in concepts]:
        raise ValueError("core embeddings do not match the photo manifest; rerun scripts.run_core")
    keep = [i for i, c in enumerate(concepts) if not args.words or c["word"] in args.words]
    if not keep:
        raise ValueError("none of --words is among the tested names")
    words = [concepts[i]["word"] for i in keep]
    target = np.array([concepts[i]["imagenet_index"] for i in keep])
    tested = np.array([c["imagenet_index"] for c in concepts])

    data = bridge_data(args.model, set(tested.tolist()), device, args.force)
    b = fit_bridge(data["x"], data["y"])
    print(f"bridge: {len(data['x'])} photos, lambda {b['lambda']}, held-out cosine {b['heldout_cosine']:.3f}", flush=True)

    # Centered directions in the model's space. Photos: relative to the bridge's photo mean.
    # Words: relative to the mean word embedding of their language (all tested words, not just the subset).
    directions = {"photo": core["photo"][keep] - b["mx"]}
    for lang in args.langs:
        directions[lang] = (core[lang] - core[lang].mean(axis=0))[keep]

    pipe = load_decoder(device)
    out_dir = CORE_DIR / "generated" / args.model
    images: dict[str, list[Image.Image]] = {}
    for name, v in directions.items():
        t = time.time()
        images[name] = draw(pipe, to_decoder_space(v, b), args.steps, args.size, SEED)
        (out_dir / name).mkdir(parents=True, exist_ok=True)
        for w, im in zip(words, images[name]):
            im.save(out_dir / name / f"{w}.jpg", quality=90)
        print(f"drew {len(v)} images for {name}: {time.time() - t:.0f} s", flush=True)
    del pipe

    rows, hit = [], {}
    for name, ims in images.items():
        logits = classify(ims, device)
        rank = (logits > logits[np.arange(len(ims)), target][:, None]).sum(axis=1) + 1
        best50 = tested[np.argmax(logits[:, tested], axis=1)]
        hit[name] = rank <= 5
        for i, w in enumerate(words):
            rows.append({"model": args.model, "condition": name, "word": w, "rank_1000": int(rank[i]),
                         "top1_1000": bool(rank[i] == 1), "top5_1000": bool(rank[i] <= 5),
                         "top1_50": bool(best50[i] == target[i])})
    df = pd.DataFrame(rows)
    summary = df.groupby("condition", sort=False).agg(n=("word", "size"), top1_1000=("top1_1000", "mean"),
                                                      top5_1000=("top5_1000", "mean"), top1_50=("top1_50", "mean"),
                                                      median_rank_1000=("rank_1000", "median")).reset_index()
    summary.insert(0, "model", args.model)
    summary["bridge_heldout_cosine"] = b["heldout_cosine"]
    suffix = "" if not args.words else "_subset"
    df.to_csv(CORE_DIR / f"generated_{args.model}{suffix}.csv", index=False)
    summary.to_csv(CORE_DIR / f"generated_{args.model}{suffix}_summary.csv", index=False, float_format="%.4f")
    names = {"photo": "photos", **{lang: LANG_NAMES[lang] for lang in args.langs}}
    contact_sheet(words, {names[k]: v for k, v in images.items()}, {names[k]: v for k, v in hit.items()}) \
        .save(CORE_DIR / f"generated_{args.model}{suffix}.jpg", quality=85)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"chance: top1_1000 0.001, top5_1000 0.005, top1_50 0.020. {time.time() - t0:.0f} s total. Written to {CORE_DIR}")


if __name__ == "__main__":
    main()
