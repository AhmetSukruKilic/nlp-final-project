#!/bin/zsh
# DINOv3-H en (also re-evaluates en for all models incl. length control), then zh for all, then DINOv3-L.
cd /Users/AhmetKilic/Workspaces/hku/nlp/project
export PYTHONUNBUFFERED=1
PY=.venv/bin/python
echo "[chain] en dinov3_h start $(date)"
$PY -m scripts.run_all --models dinov2_b clip_b16 untrained_vitb dinov3_h --langs en > results/logs/run_en_dinov3h.log 2>&1 || { echo "[chain] FAILED en dinov3_h"; exit 1; }
echo "[chain] en dinov3_h done $(date)"
$PY -m scripts.run_all --models dinov2_b clip_b16 untrained_vitb dinov3_h --langs zh > results/logs/run_zh.log 2>&1 || { echo "[chain] FAILED zh"; exit 1; }
echo "[chain] zh done $(date)"
$PY -m scripts.run_all --models dinov2_b clip_b16 untrained_vitb dinov3_h dinov3_l --langs en zh > results/logs/run_dinov3l.log 2>&1 || { echo "[chain] FAILED dinov3_l"; exit 1; }
echo "[chain] dinov3_l done $(date)"
