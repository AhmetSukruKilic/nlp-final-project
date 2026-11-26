#!/usr/bin/env bash
# GPU smoke and timing for the LoRA training (Q07 smoke on CUDA, Q08). Runs inside a GPU job:
#   bash hpc/race.sh ft_smoke 00:45 16 -- bash hpc/smoke.sh
# DATA (default data/finetune) must hold examples_{train,dev}.jsonl, dataset_stats.json and split.tsv.
# OUT (default $WORK/runs/smoke) gets one folder per run.
# 1. 8 steps per target, adapter saved, reloaded, dev metric on 12 word images (smoke ok per target).
# 2. TIMING_STEPS (default 40) steps per target at the real batch (4 x 4 = 16), for the run-time estimate.
set -euo pipefail
DATA="${DATA:-data/finetune}"
OUT="${OUT:-${WORK:-$HOME/q02_work}/runs/smoke}"
TIMING_STEPS="${TIMING_STEPS:-40}"
DTYPE="${DTYPE:-bfloat16}"
PY=.venv/bin/python
rm -rf "$OUT"; mkdir -p "$OUT"
for t in lm vision; do
  $PY -m scripts.train_lora --target $t --limit 32 --max-steps 8 --micro-batch 2 --batch 4 --dtype $DTYPE \
      --seed 0 --out "$OUT/$t" --data-dir "$DATA" --eval-dev --dev-limit 12
  ls "$OUT/$t/adapter" >/dev/null
  tail -2 "$OUT/$t/train_log.csv"
  $PY - "$t" "$OUT/$t" "$DTYPE" <<'EOF'
import sys, json, torch
from transformers import AutoModelForImageTextToText
from src.ft_train import load_adapter, torch_dtype
target, out, dtype = sys.argv[1], sys.argv[2], sys.argv[3]
base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", dtype=torch_dtype(dtype))
m = load_adapter(base, target, f"{out}/adapter")
n = sum(1 for k, _ in m.named_parameters() if "lora_" in k)
print(f"reload ok: {n} LoRA tensors", json.load(open(f"{out}/summary.json")))
EOF
  echo "smoke ok $t"
done
for t in lm vision; do
  $PY -m scripts.train_lora --target $t --max-steps "$TIMING_STEPS" --dtype $DTYPE --seed 0 \
      --out "$OUT/timing_$t" --data-dir "$DATA" --save-every 100000
  $PY -c "import json; s=json.load(open('$OUT/timing_$t/summary.json')); print('timing', '$t', s['steps'], 'steps', s['seconds'], 's', round(s['seconds']/s['steps'],3), 's/step', s['gpu'], 'peak', s['peak_gpu_gb'], 'GB')"
done
