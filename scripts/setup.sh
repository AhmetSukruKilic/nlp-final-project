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

bash scripts/fetch_fonts.sh

.venv/bin/python -m scripts.fetch_photos
.venv/bin/python -m pytest -q tests
echo "setup done. Next: .venv/bin/python -m scripts.run_core"
