"""Constants for the word-vs-photo core test. See SPEC.md."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def results_user() -> str:
    """Per-person results folder: $RESULTS_USER, else `git config user.name`, else $USER."""
    name = os.environ.get("RESULTS_USER", "")
    if not name:
        try:
            name = subprocess.run(
                ["git", "config", "user.name"], cwd=ROOT, capture_output=True, text=True, check=False
            ).stdout.strip()
        except OSError:
            name = ""
    name = name or os.environ.get("USER", "") or "unknown"
    return re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-") or "unknown"


RESULTS_DIR = ROOT / "results" / results_user()
CORE_DIR = RESULTS_DIR / "core"            # metrics and figures (committed)
EMBEDDINGS_DIR = RESULTS_DIR / "embeddings"  # gitignored
TEXTRATE_DIR = RESULTS_DIR / "textrate"    # text-rate experiment results (committed, text only)

# The paper's 200 curated single-word ImageNet-1k class names (its Table 2), from
# github.com/gjoelbye/vision-word-semantics lexicon/class_names.tsv (MIT), rows with decision = keep.
CLASS_NAMES_PATH = DATA_DIR / "paper_class_names.tsv"
N_CONCEPTS = 50     # random sample of the 200 names; 200 = all of them
SAMPLE_SEED = 0
PHOTOS_DIR = DATA_DIR / "photos"           # images gitignored, manifest.json committed
PHOTO_MANIFEST = PHOTOS_DIR / "manifest.json"
DOWNLOAD_DIR = ROOT / ".downloads"

# Ungated 256x256 copy of ImageNet-1k; only the validation split is used.
IMAGENET_REPO = "benjamin-paine/imagenet-1k-256x256"
IMAGENET_VAL_FILES = ("data/validation-00000-of-00002.parquet", "data/validation-00001-of-00002.parquet")
PHOTOS_PER_CONCEPT = 20

IMG_SIZE = 224
MAX_TEXT_WIDTH = 200
# Hand-translated word for each sampled name, one column per language. Covers the default sample only.
TRANSLATIONS_PATH = DATA_DIR / "translations.tsv"

# Languages under test, in display order. English is the reference (the names come from the paper).
LANG_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "ru": "Russian", "ar": "Arabic",
              "ja": "Japanese", "zh": "Mandarin"}
SCRIPTS = {"en": "Latin", "es": "Latin", "fr": "Latin", "ru": "Cyrillic", "ar": "Arabic",
           "ja": "Kana and kanji", "zh": "Han"}
_F = DATA_DIR / "fonts"
FONTS = {"en": _F / "NotoSans-Regular.ttf", "es": _F / "NotoSans-Regular.ttf", "fr": _F / "NotoSans-Regular.ttf",
         "ru": _F / "NotoSans-Regular.ttf", "ar": _F / "NotoSansArabic-Regular.ttf",
         "ja": _F / "NotoSansJP-Regular.otf", "zh": _F / "NotoSansSC-Regular.otf"}
# Starting size in px; render_word shrinks it until the text is at most MAX_TEXT_WIDTH wide.
FONT_SIZE = {"en": 52, "es": 52, "fr": 52, "ru": 52, "ar": 64, "ja": 96, "zh": 96}

N_PERM = 10000
N_BOOT = 1000  # bootstrap resamples over concepts for every rank-1 share's 95% interval (SPEC V+5)
SEED = 0
BATCH_SIZE = 32


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    loader: str  # "timm" | "clip_vision" | "untrained"
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


# More models (DINOv2-B, DINOv3-B/L) are in legacy/src/config.py; copy a ModelSpec here to add one.
MODELS: dict[str, ModelSpec] = {
    "dinov3_h": ModelSpec(
        key="dinov3_h",
        hf_id="vit_huge_plus_patch16_dinov3.lvd1689m",  # timm's ungated copy of Meta's DINOv3-H+ weights
        loader="timm",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    "clip_b16": ModelSpec(
        key="clip_b16",
        hf_id="openai/clip-vit-base-patch16",
        loader="clip_vision",
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    ),
    "untrained_vitb": ModelSpec(
        key="untrained_vitb",
        hf_id="ViT-B/16 config, random init",
        loader="untrained",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ),
}
