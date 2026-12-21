#!/usr/bin/env bash
# Fetch the Noto and Google fonts (OFL) into data/fonts/. Safe to rerun: a file that exists is skipped.
# Fonts are gitignored, so every fresh machine (Mac setup, Colab) runs this.
set -euo pipefail
cd "$(dirname "$0")/.."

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
echo "fonts: $(ls data/fonts | wc -l | tr -d ' ') files in data/fonts"
