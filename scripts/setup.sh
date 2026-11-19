#!/usr/bin/env bash
# One-time setup for a fresh clone. Safe to rerun: every step skips work that is already done.
#   bash scripts/setup.sh            # everything
#   SKIP_MODELS=1 bash scripts/setup.sh   # skip the ~5.5 GB model prefetch
#   NO_VENV=1 bash scripts/setup.sh       # Colab: use the system python (keeps Colab's CUDA torch)
# Downloads (all public): Noto fonts (OFL), Unihan (Unicode), Imagenette (fast.ai), model weights
# (Hugging Face: openai/clip-vit-base-patch16, facebook/dinov2-base, timm DINOv3-L/H copies).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DL="${SETUP_DOWNLOAD_DIR:-$ROOT/.downloads}"   # gitignored scratch for archives
mkdir -p "$DL"

echo "== 1/5 python env"
if [ "${NO_VENV:-0}" = "1" ]; then
  PYBIN=$(command -v python3)
  "$PYBIN" -m pip install -q -r requirements.txt
else
  if [ ! -x .venv/bin/python ]; then
    PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
    "$PY" -m venv .venv
  fi
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
  PYBIN=.venv/bin/python
fi

echo "== 2/5 fonts"
mkdir -p data/fonts
B=https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts
C=https://raw.githubusercontent.com/notofonts/noto-cjk/main
fetch() { [ -s "$2" ] || curl -fsSL -o "$2" "$1"; }
fetch "$B/NotoSans/hinted/ttf/NotoSans-Regular.ttf" data/fonts/NotoSans-Regular.ttf
fetch "$B/NotoSerif/hinted/ttf/NotoSerif-Regular.ttf" data/fonts/NotoSerif-Regular.ttf
fetch "$C/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf" data/fonts/NotoSansSC-Regular.otf
fetch "$C/Serif/SubsetOTF/SC/NotoSerifSC-Regular.otf" data/fonts/NotoSerifSC-Regular.otf
"$PYBIN" -c "
from PIL import ImageFont; import glob
for f in sorted(glob.glob('data/fonts/*')): ImageFont.truetype(f, 40)
print('fonts ok')"

echo "== 3/5 Unihan (radical control)"
if [ ! -s data/unihan/Unihan_IRGSources.txt ]; then
  mkdir -p data/unihan "$DL/unihan"
  curl -fsSL -o "$DL/unihan/Unihan.zip" https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip
  unzip -o -q "$DL/unihan/Unihan.zip" Unihan_IRGSources.txt -d "$DL/unihan"
  cp "$DL/unihan/Unihan_IRGSources.txt" data/unihan/
fi

echo "== 4/5 backgrounds (Imagenette val, about 340 MB download)"
if [ ! -s data/backgrounds/bg_11.png ]; then
  mkdir -p "$DL/imagenette"
  if [ ! -d "$DL/imagenette/imagenette2-320/val" ]; then
    curl -fsSL -o "$DL/imagenette/imagenette2-320.tgz" https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
    gzip -t "$DL/imagenette/imagenette2-320.tgz"
    tar -xzf "$DL/imagenette/imagenette2-320.tgz" -C "$DL/imagenette" imagenette2-320/val
  fi
  "$PYBIN" -m scripts.prepare_backgrounds --source imagenette \
    --imagenette-dir "$DL/imagenette/imagenette2-320/val"
fi
# The committed manifest lists the exact files everyone must use.
git diff --quiet -- data/backgrounds/manifest.json \
  || { echo "WARNING: data/backgrounds/manifest.json differs from the committed one"; git diff --stat -- data/backgrounds/manifest.json; }

echo "== 5/5 model weights (CLIP-B, DINOv2-B, DINOv3-L/H; about 5.5 GB into ~/.cache/huggingface)"
if [ "${SKIP_MODELS:-0}" != "1" ]; then
  "$PYBIN" -c "
from src.embed import load_encoder
for key in ['clip_b16', 'dinov2_b', 'dinov3_l', 'dinov3_h']:
    load_encoder(key, 'cpu'); print('cached', key)
" 2>&1 | grep -E "^cached|Error|error" || true
fi

echo "== checks"
"$PYBIN" -m pytest -q
"$PYBIN" -c "from src.config import RESULTS_DIR; print('your results folder:', RESULTS_DIR)"
echo "setup done. Next: $PYBIN -m scripts.run_pilot"
