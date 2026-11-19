"""Build data/backgrounds/ from Imagenette or a procedural fallback, plus a contact sheet for inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from src.backgrounds import IMAGENETTE_CLASSES, prepare_from_imagenette, save_procedural_manifest
from src.config import DATA_DIR, N_BACKGROUNDS, SEED

# found by inspecting results/pilot/backgrounds_sheet.png: Corona bottle label, lettered parachute,
# printed golf ball
TEXT_EXCLUDED = ("ILSVRC2012_val_00009902.JPEG", "ILSVRC2012_val_00001440.JPEG", "ILSVRC2012_val_00011431.JPEG")


def make_contact_sheet(bg_dir: Path, out_path: Path) -> None:
    files = sorted(bg_dir.glob("bg_*.png"))
    cols = 4
    rows = (len(files) + cols - 1) // cols
    size = 224
    sheet = Image.new("RGB", (cols * size, rows * size), color=(40, 40, 40))
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        r, c = divmod(i, cols)
        sheet.paste(img, (c * size, r * size))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["imagenette", "procedural"], default="imagenette")
    parser.add_argument("--imagenette-dir", type=Path, default=None, help="path to extracted imagenette2-320/val")
    parser.add_argument(
        "--exclude", nargs="*", default=list(TEXT_EXCLUDED),
        help="Imagenette file names to skip (visible text); the next file in the class is used",
    )
    args = parser.parse_args()

    out_dir = DATA_DIR / "backgrounds"

    if args.source == "imagenette":
        if args.imagenette_dir is None:
            raise SystemExit("--imagenette-dir is required for --source imagenette")
        per_class = N_BACKGROUNDS // len(IMAGENETTE_CLASSES)
        manifest = prepare_from_imagenette(
            args.imagenette_dir, out_dir, list(IMAGENETTE_CLASSES), per_class, exclude=set(args.exclude)
        )
    else:
        manifest = save_procedural_manifest(out_dir, N_BACKGROUNDS, SEED)

    print(f"wrote {len(manifest['files'])} backgrounds from source={manifest['source']} to {out_dir}")

    sheet_path = Path(__file__).resolve().parent.parent / "results" / "pilot" / "backgrounds_sheet.png"
    make_contact_sheet(out_dir, sheet_path)
    print(f"contact sheet written to {sheet_path} - inspect for visible text before proceeding")


if __name__ == "__main__":
    main()
