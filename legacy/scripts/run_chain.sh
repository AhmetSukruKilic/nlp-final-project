#!/usr/bin/env bash
# Full run in one go: English (all models incl. DINOv3-H), Chinese, then DINOv3-L.
# Existing embeddings are skipped, so rerunning after an interruption resumes cheaply.
# Writes to results/<git-user>/ (see src/config.py); logs in results/<git-user>/logs/.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
LOGS=$($PY -c "from src.config import PATHS; print(PATHS['logs'])")
mkdir -p "$LOGS"
MAIN="dinov2_b clip_b16 untrained_vitb dinov3_h"
# macOS: keep the machine awake (on AC power) until this script exits; idle sleep pauses the GPU.
# Closing the lid still sleeps the Mac unless an external display is attached.
command -v caffeinate >/dev/null && caffeinate -is -w $$ &

echo "[chain] en start $(date)"
$PY -m scripts.run_all --models $MAIN --langs en > "$LOGS/run_en.log" 2>&1 || { echo "[chain] FAILED en"; exit 1; }
echo "[chain] en done $(date)"
$PY -m scripts.run_all --models $MAIN --langs zh > "$LOGS/run_zh.log" 2>&1 || { echo "[chain] FAILED zh"; exit 1; }
echo "[chain] zh done $(date)"
$PY -m scripts.run_all --models $MAIN dinov3_l --langs en zh > "$LOGS/run_dinov3l.log" 2>&1 || { echo "[chain] FAILED dinov3_l"; exit 1; }
echo "[chain] dinov3_l done $(date)"
