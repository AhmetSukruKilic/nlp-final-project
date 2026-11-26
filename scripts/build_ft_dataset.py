"""Build the fine-tune examples (Q06, PLAN "Training contract").

    python -m scripts.build_ft_dataset               # data/finetune/examples_{train,dev}.jsonl + dataset_stats.json
    python -m scripts.build_ft_dataset --preview 24  # also a contact sheet of word images (results/<user>/core/)

Reads data/finetune/split.tsv (Q03), data/finetune/names.tsv (Q05) and the labels of the ImageNet
validation parquet (.downloads/imagenet_val/). The jsonl files are gitignored (they point at parquet rows);
dataset_stats.json is committed. `--names` and `--out` build from another names file into another folder
(used for smoke tests before the real names exist; never for the real run).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

from src.concepts import sample_concepts
from src.config import CORE_DIR, DATA_DIR, DOWNLOAD_DIR, IMAGENET_REPO, IMAGENET_VAL_FILES, SEED
from src.ft_dataset import build_examples, load_image

FT_DIR = DATA_DIR / "finetune"


def parquet_paths() -> list[Path]:
    return [Path(hf_hub_download(IMAGENET_REPO, f, repo_type="dataset", local_dir=DOWNLOAD_DIR / "imagenet_val"))
            for f in IMAGENET_VAL_FILES]


def photo_rows(paths: list[Path]) -> dict[int, list[dict]]:
    """imagenet_index -> [{"file", "row"}] of every validation photo of that class, in file order."""
    import pyarrow.parquet as pq

    out: dict[int, list[dict]] = {}
    for f, p in enumerate(paths):
        labels = pq.ParquetFile(p).read(columns=["label"]).column("label").to_numpy()
        for r in range(len(labels)):
            out.setdefault(int(labels[r]), []).append({"file": f, "row": r})
    return out


def read_tsv(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))


def preview(examples: list[dict], n: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    words = [e for e in examples if e["kind"] == "word"]
    # spread over languages and styles: take every k-th word example
    pick = words[:: max(1, len(words) // n)][:n]
    cols = 6
    fig, axes = plt.subplots((len(pick) + cols - 1) // cols, cols, figsize=(cols * 2, 2.2 * ((len(pick) + cols - 1) // cols)))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, e in zip(np.ravel(axes), pick):
        ax.imshow(load_image(e, None))
        ax.set_title(f"{e['lang']} {e['style']} {e['size_rule']}\n-> {e['answer'][:18]}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--names", type=Path, default=FT_DIR / "names.tsv")
    ap.add_argument("--out", type=Path, default=FT_DIR)
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()
    split, names = read_tsv(FT_DIR / "split.tsv"), read_tsv(args.names)
    examples = build_examples(split, names, photo_rows(parquet_paths()), SEED)
    test = {c["imagenet_index"] for c in sample_concepts()}
    args.out.mkdir(parents=True, exist_ok=True)
    stats = {"seed": SEED, "names_file": str(args.names.relative_to(DATA_DIR.parent))
             if args.names.is_relative_to(DATA_DIR.parent) else str(args.names)}
    for role, ex in examples.items():
        if any(e["imagenet_index"] in test for e in ex):
            raise ValueError(f"a test concept is in {role}")
        text = "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in ex)
        (args.out / f"examples_{role}.jsonl").write_text(text, encoding="utf-8")
        counts = Counter((e["lang"], e["kind"]) for e in ex)
        stats[role] = {"examples": len(ex), "classes": len({e["imagenet_index"] for e in ex}),
                       "by_lang_kind": {f"{l}/{k}": counts[l, k] for l, k in sorted(counts)},
                       "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        print(f"{role}: {len(ex)} examples, {stats[role]['classes']} classes, {dict(sorted(counts.items()))}")
    (args.out / "dataset_stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    if args.preview:
        CORE_DIR.mkdir(parents=True, exist_ok=True)
        preview(examples["train"], args.preview, CORE_DIR / "ft_examples_words.png")
        print("preview ->", CORE_DIR / "ft_examples_words.png")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
