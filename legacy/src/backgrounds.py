"""Load or synthesize the background photos used for rendering. See SPEC.md section 6.3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import IMG_SIZE, N_BACKGROUNDS

# (class dir, class label) - first 2 files per class, sorted by filename, from imagenette2-320/val
IMAGENETTE_CLASSES: tuple[str, ...] = (
    "n01440764",  # tench
    "n02102040",  # springer
    "n03028079",  # church
    "n03394916",  # French horn
    "n03445777",  # golf ball
    "n03888257",  # parachute
)


def load_backgrounds(bg_dir: Path, n: int = N_BACKGROUNDS) -> list[np.ndarray]:
    manifest_path = Path(bg_dir) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no manifest.json in {bg_dir}; run prepare_backgrounds.py first")
    manifest = json.loads(manifest_path.read_text())
    files = [entry["bg"] for entry in manifest["files"]][:n]
    if len(files) < n:
        raise ValueError(f"manifest only has {len(files)} backgrounds, need {n}")
    out = []
    for fname in files:
        img = Image.open(Path(bg_dir) / fname).convert("RGB")
        out.append(np.array(img))
    return out


def make_procedural_backgrounds(n: int, seed: int) -> list[np.ndarray]:
    """1/f ("pink") noise per channel plus a random linear color gradient, as a no-download fallback."""
    rng = np.random.default_rng(seed)
    out = []
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    for i in range(n):
        channels = []
        for c in range(3):
            white = rng.standard_normal((IMG_SIZE, IMG_SIZE))
            f = np.fft.fft2(white)
            fy = np.fft.fftfreq(IMG_SIZE).reshape(-1, 1)
            fx = np.fft.fftfreq(IMG_SIZE).reshape(1, -1)
            freq = np.sqrt(fy**2 + fx**2)
            freq[0, 0] = freq[freq > 0].min()
            pink = np.real(np.fft.ifft2(f / freq))
            pink = (pink - pink.min()) / (pink.max() - pink.min())
            channels.append(pink)
        img = np.stack(channels, axis=-1)

        angle = rng.uniform(0, 2 * np.pi)
        grad = (xx * np.cos(angle) + yy * np.sin(angle))
        grad = (grad - grad.min()) / (grad.max() - grad.min())
        color_a = rng.integers(0, 256, size=3)
        color_b = rng.integers(0, 256, size=3)
        gradient_img = color_a[None, None, :] * (1 - grad[..., None]) + color_b[None, None, :] * grad[..., None]

        blended = 0.5 * img * 255 + 0.5 * gradient_img
        out.append(np.clip(blended, 0, 255).astype(np.uint8))
    return out


def prepare_from_imagenette(
    src_val_dir: Path, out_dir: Path, classes: list[str], per_class: int, exclude: set[str] | None = None
) -> dict:
    """Pick the first `per_class` files per class (sorted, skipping `exclude` file names, i.e. images
    with visible text found on manual inspection), resize+center-crop to IMG_SIZE, save as bg_XX.png."""
    exclude = exclude or set()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_files = []
    idx = 0
    for cls in classes:
        cls_dir = Path(src_val_dir) / cls
        files = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
        chosen = [f for f in files if f.name not in exclude][:per_class]
        for orig in chosen:
            img = Image.open(orig).convert("RGB")
            w, h = img.size
            short = min(w, h)
            scale = IMG_SIZE / short
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            img = img.resize((new_w, new_h), Image.BICUBIC)
            left = (new_w - IMG_SIZE) // 2
            top = (new_h - IMG_SIZE) // 2
            img = img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))

            bg_name = f"bg_{idx:02d}.png"
            img.save(out_dir / bg_name)
            manifest_files.append({"bg": bg_name, "orig": f"val/{cls}/{orig.name}"})
            idx += 1

    manifest = {"source": "imagenette2-320", "excluded_for_text": sorted(exclude), "files": manifest_files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def save_procedural_manifest(out_dir: Path, n: int, seed: int) -> dict:
    """Write procedural backgrounds to disk with a manifest, so load_backgrounds works uniformly."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = make_procedural_backgrounds(n, seed)
    files = []
    for i, img in enumerate(imgs):
        bg_name = f"bg_{i:02d}.png"
        Image.fromarray(img).save(out_dir / bg_name)
        files.append({"bg": bg_name, "orig": None})
    manifest = {"source": "procedural", "files": files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
