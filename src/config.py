"""Constants shared across the pipeline. See SPEC.md section 6.1."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def results_user() -> str:
    """Per-person results folder name: $RESULTS_USER, else `git config user.name`, else $USER.
    Lowercased, only [a-z0-9_-], so teammates never write into each other's results."""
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

PATHS = {
    "backgrounds": DATA_DIR / "backgrounds",
    "fonts": DATA_DIR / "fonts",
    "unihan": DATA_DIR / "unihan" / "Unihan_IRGSources.txt",
    "vocab_en": DATA_DIR / "vocab_en.json",
    "vocab_zh": DATA_DIR / "vocab_zh.json",
    "pilot": RESULTS_DIR / "pilot",
    "embeddings": RESULTS_DIR / "embeddings",
    "metrics": RESULTS_DIR / "metrics",
    "figures": RESULTS_DIR / "figures",
    "logs": RESULTS_DIR / "logs",
}

IMG_SIZE = 224
N_BACKGROUNDS = 12
STROKE_WIDTH = 2
JITTER_PX = 24
MAX_TEXT_WIDTH = 200
BBOX_PAD = 4
K = 10
N_PERM = 2000  # paper: 2,000 permutations per test
N_SUBSETS = 1000  # paper: purity SE from 1,000 random 80% word subsets
SEED = 0
BATCH_SIZE = 64

FONTS: dict[str, tuple[Path, Path]] = {
    # lang -> (sans path, serif path)
    "en": (PATHS["fonts"] / "NotoSans-Regular.ttf", PATHS["fonts"] / "NotoSerif-Regular.ttf"),
    "zh": (PATHS["fonts"] / "NotoSansSC-Regular.otf", PATHS["fonts"] / "NotoSerifSC-Regular.otf"),
}

FONT_SIZES: dict[str, tuple[int, int]] = {"en": (36, 52), "zh": (48, 72)}

COLOR_SCHEMES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((255, 255, 255), (0, 0, 0)),
    ((0, 0, 0), (255, 255, 255)),
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    loader: str  # "auto" -> AutoModel, "clip_vision" -> CLIPVisionModel, "untrained" -> random-init ViTModel,
    #              "timm" -> timm.create_model(hf_id) (DINOv3 via timm's ungated copies)
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    dim: int = 768


MODELS: dict[str, ModelSpec] = {
    "dinov2_b": ModelSpec(
        key="dinov2_b",
        hf_id="facebook/dinov2-base",
        loader="auto",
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
    # Paper baseline: ViT-B configuration with one random initialization (seed SEED).
    "untrained_vitb": ModelSpec(
        key="untrained_vitb",
        hf_id="google/vit-base-patch16-224 (config only, random init)",
        loader="untrained",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ),
    # Paper: DINOv3-B performs at the untrained level; DINOv3-L shows weaker structure; DINOv3-H (and 7B)
    # organize words by meaning. H is the main self-supervised model here (7B is too slow locally).
    "dinov3_b": ModelSpec(
        key="dinov3_b",
        hf_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
        loader="auto",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    "dinov3_l": ModelSpec(
        key="dinov3_l",
        hf_id="vit_large_patch16_dinov3.lvd1689m",  # timm copy of facebook/dinov3-vitl16-pretrain-lvd1689m
        loader="timm",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        dim=1024,
    ),
    "dinov3_h": ModelSpec(
        key="dinov3_h",
        hf_id="vit_huge_plus_patch16_dinov3.lvd1689m",  # timm copy of facebook/dinov3-vith16plus-pretrain-lvd1689m
        loader="timm",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        dim=1280,
    ),
}


@dataclass(frozen=True)
class RenderSetting:
    font_path: Path
    font_size: int
    fill: tuple[int, int, int]
    stroke: tuple[int, int, int]


def settings_for(lang: str) -> list[RenderSetting]:
    """8 settings per language, order: font > size > color."""
    sans, serif = FONTS[lang]
    sizes = FONT_SIZES[lang]
    out: list[RenderSetting] = []
    for font_path in (sans, serif):
        for size in sizes:
            for fill, stroke in COLOR_SCHEMES:
                out.append(RenderSetting(font_path=font_path, font_size=size, fill=fill, stroke=stroke))
    return out
