"""Extract ImageNet-1k validation photos for the sampled concepts (src/concepts.py).

    python -m scripts.fetch_photos

Writes data/photos/<word>/NN.png (224x224, gitignored) and data/photos/manifest.json (committed).
Rerun after changing N_CONCEPTS, SAMPLE_SEED or PHOTOS_PER_CONCEPT in src/config.py.
First run downloads two parquet files, about 700 MB, into .downloads/.
"""

from __future__ import annotations

import io
import json
import shutil

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from src.concepts import sample_concepts
from src.config import (DOWNLOAD_DIR, IMAGENET_REPO, IMAGENET_VAL_FILES, IMG_SIZE, N_CONCEPTS, PHOTO_MANIFEST,
                        PHOTOS_DIR, PHOTOS_PER_CONCEPT, SAMPLE_SEED)


def main() -> None:
    concepts = sample_concepts()
    paths = [hf_hub_download(IMAGENET_REPO, f, repo_type="dataset", local_dir=DOWNLOAD_DIR / "imagenet_val")
             for f in IMAGENET_VAL_FILES]
    files = [pq.ParquetFile(p) for p in paths]
    names = json.loads(files[0].schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    labels = [f.read(columns=["label"]).column("label").to_numpy() for f in files]

    # The first PHOTOS_PER_CONCEPT validation rows of each concept's class, in file order.
    chosen: dict[str, list[dict]] = {}
    for c in concepts:
        if names[c["imagenet_index"]] != c["class_name"]:
            raise ValueError(f"class index mismatch for {c['word']}: {names[c['imagenet_index']]!r}")
        rows = [{"file": f, "row": int(r)} for f, lab in enumerate(labels)
                for r in np.flatnonzero(lab == c["imagenet_index"])][:PHOTOS_PER_CONCEPT]
        if len(rows) < PHOTOS_PER_CONCEPT:
            raise ValueError(f"only {len(rows)} photos for {c['word']}")
        chosen[c["word"]] = rows

    if PHOTOS_DIR.exists():  # drop photos of concepts from an earlier sample
        for d in PHOTOS_DIR.iterdir():
            if d.is_dir():
                shutil.rmtree(d)

    wanted = {(p["file"], p["row"]): (word, i) for word, plist in chosen.items() for i, p in enumerate(plist)}
    crop = (256 - IMG_SIZE) // 2
    for f_idx, pf in enumerate(files):
        start = 0
        for g in range(pf.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            rows = [r for r in range(start, start + n) if (f_idx, r) in wanted]
            if rows:
                images = pf.read_row_group(g, columns=["image"]).column("image").to_pylist()
                for r in rows:
                    word, i = wanted[(f_idx, r)]
                    img = Image.open(io.BytesIO(images[r - start]["bytes"])).convert("RGB")
                    if img.size != (256, 256):
                        raise ValueError(f"unexpected image size {img.size}")
                    out = PHOTOS_DIR / word / f"{i:02d}.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    img.crop((crop, crop, crop + IMG_SIZE, crop + IMG_SIZE)).save(out)
            start += n

    manifest = {
        "source": IMAGENET_REPO,
        "split_files": list(IMAGENET_VAL_FILES),
        "crop": f"center {IMG_SIZE}x{IMG_SIZE} of 256x256",
        "n_concepts": N_CONCEPTS, "sample_seed": SAMPLE_SEED, "photos_per_concept": PHOTOS_PER_CONCEPT,
        "concepts": [{k: c[k] for k in ("word", "wnid", "imagenet_index", "category")} for c in concepts],
        "photos": chosen,
    }
    PHOTO_MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    by_cat: dict[str, list[str]] = {}
    for c in concepts:
        by_cat.setdefault(c["category"], []).append(c["word"])
    for cat, words in sorted(by_cat.items()):
        print(f"{cat:11s} {len(words):2d}  {', '.join(words)}")
    print(f"{len(wanted)} photos in {PHOTOS_DIR}")


if __name__ == "__main__":
    main()
