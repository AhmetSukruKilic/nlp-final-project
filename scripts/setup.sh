#!/usr/bin/env bash
# One-time setup for a fresh clone. Safe to rerun.
# Downloads (all public): Noto fonts (OFL), ImageNet validation parquet (about 700 MB, into .downloads/).
# Model weights (DINOv3-H about 3.4 GB, CLIP-B about 0.6 GB) download on first run into ~/.cache/huggingface.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
  "$PY" -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

mkdir -p data/fonts
fetch() { [ -s "$2" ] || curl -fsSL -o "$2" "$1"; }
fetch https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoSans/hinted/ttf/NotoSans-Regular.ttf data/fonts/NotoSans-Regular.ttf
fetch https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf data/fonts/NotoSansSC-Regular.otf
fetch https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/SubsetOTF/JP/NotoSansJP-Regular.otf data/fonts/NotoSansJP-Regular.otf
fetch https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoSansArabic/hinted/ttf/NotoSansArabic-Regular.ttf data/fonts/NotoSansArabic-Regular.ttf
# Rendering robustness (SPEC V+4): serif, bold and handwriting-like fonts.
fetch https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoSerif/hinted/ttf/NotoSerif-Regular.ttf data/fonts/NotoSerif-Regular.ttf
fetch https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/SubsetOTF/SC/NotoSerifSC-Regular.otf data/fonts/NotoSerifSC-Regular.otf
fetch https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoSans/hinted/ttf/NotoSans-Bold.ttf data/fonts/NotoSans-Bold.ttf
fetch https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/SubsetOTF/SC/NotoSansSC-Bold.otf data/fonts/NotoSansSC-Bold.otf
fetch "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf" data/fonts/Caveat.ttf
fetch https://raw.githubusercontent.com/google/fonts/main/ofl/mashanzheng/MaShanZheng-Regular.ttf data/fonts/MaShanZheng-Regular.ttf
# Arabic in the four V+4 styles for the fine-tune word images (Q06): serif, bold, handwriting-like.
fetch https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoNaskhArabic/hinted/ttf/NotoNaskhArabic-Regular.ttf data/fonts/NotoNaskhArabic-Regular.ttf
fetch https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoSansArabic/hinted/ttf/NotoSansArabic-Bold.ttf data/fonts/NotoSansArabic-Bold.ttf
fetch https://raw.githubusercontent.com/google/fonts/main/ofl/arefruqaa/ArefRuqaa-Regular.ttf data/fonts/ArefRuqaa-Regular.ttf

.venv/bin/python -m scripts.fetch_photos
.venv/bin/python -m pytest -q tests
echo "setup done. Next: .venv/bin/python -m scripts.run_core"
