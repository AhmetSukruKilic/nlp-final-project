"""Fetch ImageNet photos of the text-rate experiment's 10 classes (ADR-TR01, ADR-TR02).

    python -m scripts.textrate_fetch --out DIR                  # every train photo of the 10 classes (Colab)
    python -m scripts.textrate_fetch --per-class 30 --out DIR   # smoke data on the Mac

Writes <out>/train.npz, <out>/val.npz (the first 50 val photos per class) and <out>/fetch_meta.json. Images
are uint8 256x256x3 exactly as decoded. The train shards are sorted by label (about 25 classes each), so
only the shards whose label range holds one of the 10 classes are downloaded (ADR-TR15), found from the
parquet footers' row-group statistics. Each is deleted right after it is read, so at most one (about
0.45 GB) is on disk at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image

from src.concepts import load_class_names
from src.config import DOWNLOAD_DIR, IMAGENET_REPO, IMAGENET_VAL_FILES, PHOTO_MANIFEST

N_CLASSES = 10
CLASS_SEED = 0
VAL_PER_CLASS = 50
N_TRAIN_SHARDS = 40
EXPECTED = ["accordion", "acorn", "backpack", "bikini", "castle", "crib", "jay", "leopard", "pelican", "scorpion"]
TRAIN_DIR = DOWNLOAD_DIR / "imagenet_train"
VAL_DIR = DOWNLOAD_DIR / "imagenet_val"


def train_file(i: int) -> str:
    return f"data/train-{i:05d}-of-{N_TRAIN_SHARDS:05d}.parquet"


def shard_label_ranges(n: int = N_TRAIN_SHARDS) -> list[tuple[int, int]]:
    """(min, max) ImageNet label of each train shard, from its parquet footer only (no image bytes)."""
    fs = HfFileSystem()
    ranges = []
    for i in range(n):
        with fs.open(f"datasets/{IMAGENET_REPO}/{train_file(i)}", "rb") as f:
            md = pq.ParquetFile(f).metadata
        col = [md.schema.column(j).name for j in range(md.num_columns)].index("label")
        stats = [md.row_group(g).column(col).statistics for g in range(md.num_row_groups)]
        if not all(s is not None and s.has_min_max for s in stats):
            raise ValueError(f"{train_file(i)} has no label statistics")
        ranges.append((min(s.min for s in stats), max(s.max for s in stats)))
    return ranges


def shards_for(ranges: list[tuple[int, int]], indices: list[int]) -> dict[int, list[int]]:
    """Shard -> the given ImageNet indices inside its (min, max) label range, for shards holding any."""
    out = {}
    for shard, (lo, hi) in enumerate(ranges):
        inside = [i for i in indices if lo <= i <= hi]
        if inside:
            out[shard] = inside
    return out


def classes_from_manifest(manifest: dict) -> list[dict]:
    """The seed-0 draw of ADR-TR01 over the manifest's concepts in file order, sorted by word."""
    concepts = manifest["concepts"]
    words = sorted(np.random.default_rng(CLASS_SEED).choice([c["word"] for c in concepts], N_CLASSES,
                                                             replace=False))
    by_word = {c["word"]: c for c in concepts}
    classes = [{"word": str(w), "imagenet_index": int(by_word[w]["imagenet_index"])} for w in words]
    if [c["word"] for c in classes] != EXPECTED:
        raise ValueError(f"class draw changed: {[c['word'] for c in classes]}")
    return classes


def select_rows(labels: np.ndarray, index_to_label: dict[int, int], limit: int | None) -> list[tuple[int, int]]:
    """(row, label) for rows whose ImageNet index is mapped, in file order; at most `limit` per label."""
    counts: dict[int, int] = {}
    out = []
    for row, idx in enumerate(np.asarray(labels).tolist()):
        lab = index_to_label.get(int(idx))
        if lab is None or (limit is not None and counts.get(lab, 0) >= limit):
            continue
        counts[lab] = counts.get(lab, 0) + 1
        out.append((row, lab))
    return out


def cap_rows(sel: list[tuple[int, int]], taken: np.ndarray, limit: int | None) -> list[tuple[int, int]]:
    """Keep (row, label) pairs while the label's running count `taken` (updated in place) is under `limit`.
    The count is shared across shards, so a class split over two shards is capped once."""
    kept = []
    for r, c in sel:
        if limit is None or taken[c] < limit:
            taken[c] += 1
            kept.append((r, c))
    return kept


def label_names(pf: pq.ParquetFile) -> list[str]:
    return json.loads(pf.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]


def check_names(names: list[str], classes: list[dict]) -> None:
    """Fail loudly if a class's ImageNet index points at another class name in this shard."""
    class_name = {r["word"]: r["class_name"] for r in load_class_names()}
    for c in classes:
        if names[c["imagenet_index"]] != class_name[c["word"]]:
            raise ValueError(f"class index mismatch for {c['word']}: {names[c['imagenet_index']]!r}")


def read_images(pf: pq.ParquetFile, rows: list[int]) -> np.ndarray:
    """Decode the given rows (sorted) of the `image` column to uint8 (n, 256, 256, 3)."""
    wanted = set(rows)
    out = []
    start = 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        here = [r for r in range(start, start + n) if r in wanted]
        if here:
            images = pf.read_row_group(g, columns=["image"]).column("image").to_pylist()
            for r in here:
                img = Image.open(io.BytesIO(images[r - start]["bytes"])).convert("RGB")
                if img.size != (256, 256):
                    raise ValueError(f"unexpected image size {img.size} at row {r}")
                out.append(np.asarray(img, dtype=np.uint8))
        start += n
    if len(out) != len(rows):
        raise ValueError(f"read {len(out)} of {len(rows)} rows")
    return np.stack(out) if out else np.zeros((0, 256, 256, 3), np.uint8)


def read_split(paths: list[tuple[str, Path]], classes: list[dict], limit: int | None, delete: bool,
               taken: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Rows of the 10 classes from each (name, path) shard, at most `limit` per class counted across shards
    and across calls sharing `taken`; optionally delete each shard after reading."""
    index_to_label = {c["imagenet_index"]: i for i, c in enumerate(classes)}
    images, labels, src_file, src_row = [], [], [], []
    taken = np.zeros(len(classes), int) if taken is None else taken
    for name, path in paths:
        pf = pq.ParquetFile(path)
        check_names(label_names(pf), classes)
        lab = pf.read(columns=["label"]).column("label").to_numpy()
        sel = cap_rows(select_rows(lab, index_to_label, None), taken, limit)
        if sel:
            images.append(read_images(pf, [r for r, _ in sel]))
            labels.extend(c for _, c in sel)
            src_file.extend([Path(name).name] * len(sel))
            src_row.extend(r for r, _ in sel)
        print(f"  {Path(name).name}: {len(sel)} photos")
        del pf
        if delete:
            remove_shard(path)
    return {
        "images": np.concatenate(images) if images else np.zeros((0, 256, 256, 3), np.uint8),
        "labels": np.asarray(labels, dtype=np.int64),
        "src_file": np.asarray(src_file, dtype=str),
        "src_row": np.asarray(src_row, dtype=np.int64),
    }


def remove_shard(path: Path) -> None:
    """Delete a downloaded shard and the huggingface_hub bookkeeping kept next to it."""
    path = Path(path)
    path.unlink(missing_ok=True)
    for meta in TRAIN_DIR.glob(f".cache/huggingface/download/**/{path.name}*"):
        meta.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DOWNLOAD_DIR / "textrate")
    ap.add_argument("--per-class", type=int, default=None,
                    help="at most N train photos per class, first in file order (smoke runs); default all")
    ap.add_argument("--shards", type=str, default=None,
                    help="debug only: explicit train shard list, e.g. 12,13; default the shards holding the classes")
    ap.add_argument("--keep-shards", action="store_true", help="debug only: keep train shards on disk")
    args = ap.parse_args(argv)
    if args.per_class is not None and args.per_class < 1:
        raise SystemExit("--per-class must be at least 1")

    classes = classes_from_manifest(json.loads(PHOTO_MANIFEST.read_text()))
    words = [c["word"] for c in classes]
    label_of = {c["imagenet_index"]: i for i, c in enumerate(classes)}
    print("locating train shards from parquet footers")
    holds = shards_for(shard_label_ranges(), list(label_of))
    if args.shards:
        wanted = [int(s) for s in args.shards.split(",")]
        if any(not 0 <= s < N_TRAIN_SHARDS for s in wanted):
            raise SystemExit(f"shards must be in 0..{N_TRAIN_SHARDS - 1}, got {wanted}")
        holds = {s: holds.get(s, []) for s in wanted}
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"val: {len(IMAGENET_VAL_FILES)} shards")
    val_paths = [(f, Path(hf_hub_download(IMAGENET_REPO, f, repo_type="dataset", local_dir=VAL_DIR)))
                 for f in IMAGENET_VAL_FILES]
    val = read_split(val_paths, classes, VAL_PER_CLASS, delete=False)
    val_counts = np.bincount(val["labels"], minlength=len(classes))
    if (val_counts != VAL_PER_CLASS).any():
        raise ValueError(f"val counts {val_counts.tolist()}, expected {VAL_PER_CLASS} each")

    print(f"train: shards {sorted(holds)}")
    parts, read = [], []
    taken = np.zeros(len(classes), int)
    for s, indices in sorted(holds.items()):
        if args.per_class is not None and all(taken[label_of[i]] >= args.per_class for i in indices):
            print(f"  {Path(train_file(s)).name}: skipped, its classes are full")
            continue
        f = train_file(s)
        p = Path(hf_hub_download(IMAGENET_REPO, f, repo_type="dataset", local_dir=TRAIN_DIR))
        parts.append(read_split([(f, p)], classes, args.per_class, delete=not args.keep_shards, taken=taken))
        read.append(s)
    train = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    train_counts = np.bincount(train["labels"], minlength=len(classes))
    if (train_counts == 0).any():
        raise ValueError(f"no train photos for {[w for w, n in zip(words, train_counts) if n == 0]}")

    np.savez(args.out / "train.npz", **train)
    np.savez(args.out / "val.npz", **val)
    meta = {
        "source": IMAGENET_REPO,
        "classes": classes,
        "train_counts": dict(zip(words, train_counts.tolist())),
        "val_counts": dict(zip(words, val_counts.tolist())),
        "per_class": args.per_class,
        "train_shards": [train_file(s) for s in read],
        "val_shards": list(IMAGENET_VAL_FILES),
        "sha256": {n: sha256(args.out / n) for n in ("train.npz", "val.npz")},
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (args.out / "fetch_meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    print(f"\n{'class':10s} {'index':>5s} {'train':>6s} {'val':>4s}")
    for c, nt, nv in zip(classes, train_counts, val_counts):
        print(f"{c['word']:10s} {c['imagenet_index']:5d} {nt:6d} {nv:4d}")
    print(f"{'total':10s} {'':5s} {train_counts.sum():6d} {val_counts.sum():4d}")
    print(f"wrote {args.out}/train.npz, val.npz, fetch_meta.json")
    if not args.keep_shards and TRAIN_DIR.exists() and not any(TRAIN_DIR.rglob("*.parquet")):
        shutil.rmtree(TRAIN_DIR)


if __name__ == "__main__":
    main()
