#!/usr/bin/env bash
# One-time setup of this repo on DTU HPC. Run on a login node (downloads are allowed there), from the
# repo root:  bash hpc/setup.sh
# Large files go to scratch, not the small home quota: set WORK before running, for example
#   export WORK=/work3/$USER   (check your own scratch path; `getquota_work3.sh` or DTU's HPC pages)
# Downloads: Python packages, Noto fonts, ImageNet validation parquet (about 700 MB), and the Qwen2.5-VL-3B
# weights (about 7.5 GB) into $HF_HOME on scratch. Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${WORK:?set WORK to your scratch folder, e.g. export WORK=/work3/\$USER}"
export HF_HOME="$WORK/hf_cache"
mkdir -p "$HF_HOME" "$WORK/downloads"

# Keep the 700 MB parquet on scratch: .downloads/ in the repo becomes a link to it.
if [ ! -e .downloads ]; then ln -s "$WORK/downloads" .downloads; fi

# Python: pick the newest python3 module the cluster offers (list them with `module avail python3`).
module load python3 2>/dev/null || echo "no python3 module loaded; using $(command -v python3)"
unset PYTHONHOME PYTHONPATH   # the DTU python3 module sets these, which breaks .venv

# scripts/setup.sh builds .venv, installs requirements.txt (CUDA torch on Linux), fetches the fonts and
# the photos, and runs the tests. Nothing in it is Mac-specific.
bash scripts/setup.sh

# Qwen weights, so the GPU job does not download them (compute nodes may have no internet).
# hf_transfer downloads in parallel chunks, much faster than one stream; an interrupted download
# resumes when this script runs again.
.venv/bin/pip install -q hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
.venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
from src.vlm import VLM_ID
print(snapshot_download(VLM_ID))
EOF

echo "hpc setup done. HF_HOME=$HF_HOME. Next: bsub < hpc/q02.lsf"
