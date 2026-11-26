"""Build the leakage-proof class split for the LoRA fine-tune (SPEC Part F, ADR-QL05).

    python -m scripts.build_ft_split

Reads the 1,000 ImageNet class names from the schema metadata of the validation parquet (downloaded by
scripts/fetch_photos.py into .downloads/imagenet_val/, about 700 MB on first run), the 200 paper names and
the 50 test concepts. Writes data/finetune/split.tsv (`imagenet_index, class_name, english, role`) and
prints the pool size, the classes dropped by the word-overlap rule (10 examples) and the train/dev counts.
Deterministic: a rerun writes a byte-identical file.
"""

from __future__ import annotations

import csv
import json

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from src.concepts import load_class_names, sample_concepts
from src.config import DATA_DIR, DOWNLOAD_DIR, IMAGENET_REPO, IMAGENET_VAL_FILES, SEED
from src.ft_split import N_DEV, pool, split, words_of

SPLIT_PATH = DATA_DIR / "finetune" / "split.tsv"
COLUMNS = ("imagenet_index", "class_name", "english", "role")


def imagenet_names() -> list[str]:
    """The 1,000 class names, position = class index, from the first validation parquet's metadata."""
    path = hf_hub_download(IMAGENET_REPO, IMAGENET_VAL_FILES[0], repo_type="dataset",
                           local_dir=DOWNLOAD_DIR / "imagenet_val")
    meta = json.loads(pq.ParquetFile(path).schema_arrow.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    if len(names) == 1001 and names[-1] == "none":  # this parquet adds a placeholder label at index 1000
        names = names[:1000]
    if len(names) != 1000:
        raise ValueError(f"expected 1000 ImageNet classes, got {len(names)}")
    return names


def main() -> None:
    names = imagenet_names()
    paper, test = load_class_names(), sample_concepts()
    for r in paper:  # same check as fetch_photos: the paper's index must name the same class
        if names[r["imagenet_index"]] != r["class_name"]:
            raise ValueError(f"class index mismatch for {r['word']}: {names[r['imagenet_index']]!r}")
    kept, dropped = pool(names, paper, test)
    _, dropped_any_len = pool(names, paper, test, min_len=1)
    short = len(dropped_any_len) - len(dropped)
    rows = split(kept, N_DEV, SEED)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    test_words = set().union(*(words_of(c["class_name"]) for c in test))
    print(f"ImageNet classes: {len(names)}, paper classes removed: {len(paper)}, test words: {len(test_words)}")
    print(f"classes kept only because words shorter than 3 letters are ignored: {short}")
    print(f"pool before overlap rule: {len(kept) + len(dropped)}, dropped by overlap: {len(dropped)}")
    for r in dropped[:10]:
        print(f"  {r['imagenet_index']:4d} {r['class_name']!r} (shares: {r['shared']})")
    print(f"train: {sum(r['role'] == 'train' for r in rows)}, dev: {sum(r['role'] == 'dev' for r in rows)}"
          f" -> {SPLIT_PATH.relative_to(DATA_DIR.parent)}")


if __name__ == "__main__":
    main()
