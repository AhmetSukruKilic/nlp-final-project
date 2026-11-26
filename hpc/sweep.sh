#!/usr/bin/env bash
# Q09 learning-rate sweep: every target the gate allows (results/<user>/core/vlm_gate.csv) x lr in
# {5e-5, 1e-4, 2e-4}, seed 0. Each run is one hpc/train.sh job (first free GPU of gpua100/gpua40/gpul40s).
#   WALL=03:00 bash hpc/sweep.sh            # from a login node, after data/finetune/ is built (Q06)
# Final seeds afterwards: SEEDS="1 2" LRS_lm=<pick> LRS_vision=<pick> bash hpc/sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."
WALL="${WALL:?set WALL from the timing in Q08 Notes}"
SEEDS="${SEEDS:-0}"
TARGETS=$(.venv/bin/python - <<'PY'
import pandas as pd
from src.config import CORE_DIR
v = set(pd.read_csv(CORE_DIR / "vlm_gate.csv").verdict)
print(" ".join(t for t, verdict in (("lm", "train-A"), ("vision", "train-B")) if verdict in v))
PY
)
[ -n "$TARGETS" ] || { echo "the gate allows no run (vlm_gate.csv)"; exit 1; }
for f in examples_train.jsonl examples_dev.jsonl dataset_stats.json split.tsv; do
  [ -s "data/finetune/$f" ] || { echo "data/finetune/$f missing: build the dataset first (Q05, Q06)"; exit 1; }
done
for t in $TARGETS; do
  var="LRS_$t"; lrs="${!var:-5e-5 1e-4 2e-4}"
  for lr in $lrs; do for s in $SEEDS; do
    echo "== $t lr $lr seed $s"
    TARGET=$t LR=$lr SEED=$s WALL=$WALL bash hpc/train.sh | grep -E "submitted|already|lock"
  done; done
done
