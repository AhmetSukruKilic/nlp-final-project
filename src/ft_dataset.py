"""Training and dev examples for the LoRA fine-tune (Q06, PLAN "Training contract", ADR-QL01, ADR-QL03).

One example = one image, one question, one answer, in the chat template Part V uses (`src.vlm.VLM.prompt`):
- word image of the class name in X (es, ru, ar), 4 font styles x 2 size rules -> the English name, asked
  with V+3's `ASK["pixels", "english"]` verbatim;
- photo of the class (8 per class and language, drawn with the seed) -> the name in X.
Per train class 3 x (8 + 8) = 48 examples. Photos are referenced as {"file", "row"} into the ImageNet
validation parquet and center-cropped 256 -> 224 like scripts/fetch_photos.py; nothing is copied.
Labels are -100 on every prompt and image token; the loss sees only the answer and `<|im_end|>`.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import DATA_DIR, FONT_SIZE, IMG_SIZE, LANG_NAMES
from src.render import render_word

LANGS = ("es", "ru", "ar")
STYLES = ("sans", "serif", "bold", "hand")
SIZE_RULES = ("lang", "fixed")   # as scripts/run_rendering.py (V+4)
FIXED_SIZE = 64                  # as scripts/run_rendering.py
PHOTOS_PER_CLASS = 8
# V+3's word-image question, copied by a test from scripts/run_behaviour.ASK (importing that script pulls in
# the model code); test_word_question_is_v3_verbatim fails if the two ever differ.
WORD_QUESTION = "What is the English word for what is written in this image? Answer with one word."
PHOTO_QUESTION = "What is this called in {language}? Answer with the name only."
END = "<|im_end|>"
IGNORE = -100

_F = DATA_DIR / "fonts"
FONTS = {  # style -> font for Latin and Cyrillic (V+4's) and for Arabic (Q06)
    "sans": {"latin": _F / "NotoSans-Regular.ttf", "ar": _F / "NotoSansArabic-Regular.ttf"},
    "serif": {"latin": _F / "NotoSerif-Regular.ttf", "ar": _F / "NotoNaskhArabic-Regular.ttf"},
    "bold": {"latin": _F / "NotoSans-Bold.ttf", "ar": _F / "NotoSansArabic-Bold.ttf"},
    "hand": {"latin": _F / "Caveat.ttf", "ar": _F / "ArefRuqaa-Regular.ttf"},
}


def font_for(style: str, lang: str) -> Path:
    return FONTS[style]["ar" if lang == "ar" else "latin"]


def size_of(rule: str, lang: str) -> int:
    return FONT_SIZE[lang] if rule == "lang" else FIXED_SIZE


def build_examples(split_rows: list[dict], name_rows: list[dict], photo_rows: dict[int, list[dict]],
                   seed: int) -> dict[str, list[dict]]:
    """{"train": [...], "dev": [...]}. `split_rows`: Q03's split.tsv; `name_rows`: Q05's names.tsv;
    `photo_rows`: imagenet_index -> that class's validation rows [{"file", "row"}] in file order.
    A class-language pair whose name is blank (leak-dropped) gets no example."""
    names = {int(r["imagenet_index"]): r for r in name_rows}
    out = {"train": [], "dev": []}
    for r in sorted(split_rows, key=lambda r: int(r["imagenet_index"])):
        idx, role = int(r["imagenet_index"]), r["role"]
        english = r["english"]
        for li, lang in enumerate(LANGS):
            name = names.get(idx, {}).get(lang, "").strip()
            if not name:
                continue
            base = {"imagenet_index": idx, "lang": lang, "role": role}
            for style in STYLES:
                for rule in SIZE_RULES:
                    out[role].append({**base, "kind": "word", "text": name, "style": style, "size_rule": rule,
                                      "question": WORD_QUESTION, "answer": english})
            rows = photo_rows[idx]
            if len(rows) < PHOTOS_PER_CLASS:
                raise ValueError(f"class {idx} has only {len(rows)} photos")
            pick = np.random.default_rng([seed, idx, li]).choice(len(rows), PHOTOS_PER_CLASS, replace=False)
            for k in sorted(pick.tolist()):
                out[role].append({**base, "kind": "photo", "photo": dict(rows[k]),
                                  "question": PHOTO_QUESTION.format(language=LANG_NAMES[lang]), "answer": name})
    return out


class PhotoStore:
    """Encoded bytes of the parquet rows the examples use, read once; `image(file, row)` crops to 224."""

    def __init__(self, parquet_paths: list[Path], wanted: set[tuple[int, int]]):
        import pyarrow.parquet as pq

        self._bytes: dict[tuple[int, int], bytes] = {}
        for f, path in enumerate(parquet_paths):
            pf = pq.ParquetFile(path)
            start = 0
            for g in range(pf.num_row_groups):
                n = pf.metadata.row_group(g).num_rows
                rows = [r for r in range(start, start + n) if (f, r) in wanted]
                if rows:
                    col = pf.read_row_group(g, columns=["image"]).column("image")
                    for r in rows:
                        self._bytes[f, r] = col[r - start].as_py()["bytes"]
                start += n
        missing = wanted - set(self._bytes)
        if missing:
            raise ValueError(f"{len(missing)} photo rows not found, e.g. {sorted(missing)[:3]}")

    def image(self, file: int, row: int) -> np.ndarray:
        img = Image.open(io.BytesIO(self._bytes[file, row])).convert("RGB")
        if img.size != (256, 256):
            raise ValueError(f"unexpected image size {img.size}")
        c = (256 - IMG_SIZE) // 2
        return np.asarray(img.crop((c, c, c + IMG_SIZE, c + IMG_SIZE)), dtype=np.uint8)


def load_image(example: dict, photos: PhotoStore | None) -> np.ndarray:
    """(224, 224, 3) uint8 for one example."""
    if example["kind"] == "word":
        lang = example["lang"]
        return render_word(example["text"], font_for(example["style"], lang), size_of(example["size_rule"], lang))
    return photos.image(example["photo"]["file"], example["photo"]["row"])


def prompt(processor, question: str) -> str:
    """The Part V template (`src.vlm.VLM.prompt`) with the question as the text slot."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def encode(processor, example: dict, image: np.ndarray) -> dict:
    """input_ids, attention_mask, pixel_values, image_grid_thw and labels for one example (batch of 1)."""
    pil = Image.fromarray(image)
    head = prompt(processor, example["question"])
    full = processor(text=[head + example["answer"] + END], images=[pil], return_tensors="pt")
    head_ids = processor(text=[head], images=[pil], return_tensors="pt")["input_ids"][0]
    n_head = len(head_ids)
    ids = full["input_ids"][0]
    if len(ids) <= n_head or not bool((ids[:n_head] == head_ids).all()):
        raise ValueError("prompt tokens change when the answer is appended")
    labels = ids.clone()
    labels[:n_head] = IGNORE
    return {"input_ids": ids, "attention_mask": full["attention_mask"][0], "pixel_values": full["pixel_values"],
            "image_grid_thw": full["image_grid_thw"], "labels": labels}


def collate(processor, encoded: list[dict]) -> dict:
    """Right-pad a list of `encode` outputs into one batch (labels padded with -100)."""
    import torch

    pad = processor.tokenizer.pad_token_id
    n = max(len(e["input_ids"]) for e in encoded)

    def padded(key, value):
        return torch.stack([torch.nn.functional.pad(e[key], (0, n - len(e[key])), value=value) for e in encoded])

    return {"input_ids": padded("input_ids", pad), "attention_mask": padded("attention_mask", 0),
            "labels": padded("labels", IGNORE),
            "pixel_values": torch.cat([e["pixel_values"] for e in encoded]),
            "image_grid_thw": torch.cat([e["image_grid_thw"] for e in encoded])}
