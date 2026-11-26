#!/usr/bin/env bash
# One LoRA training run on DTU HPC (Q08, Q09), started through hpc/race.sh so it takes the first free GPU:
#   TARGET=lm LR=1e-4 SEED=0 WALL=04:00 bash hpc/train.sh            # submits the job (from a login node)
# Inside the job it trains with --resume (a no-op on the first part) and --max-minutes = wall time minus
# 15 minutes. If the run did not finish, it checkpoints and resubmits the next part of itself.
# Runs go to $WORK/runs/<target>_lr<lr>_s<seed>/ (adapter, train_log.csv, config.json, summary.json,
# dev_metric.json). EXTRA="--limit 3200" adds flags (timing runs).
set -euo pipefail
: "${TARGET:?lm or vision}" "${LR:?learning rate}" "${SEED:?seed}"
WALL="${WALL:-04:00}"
DTYPE="${DTYPE:-bfloat16}"
EXTRA="${EXTRA:-}"
TAG="${TAG:-}"
export WORK="${WORK:-$HOME/q02_work}"
RUN="${TARGET}_lr${LR}_s${SEED}${TAG}"
OUT="$WORK/runs/$RUN"
PART="${PART:-1}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

if [ -z "${LSB_JOBID:-}" ] || [ "${INSIDE:-0}" != 1 ]; then   # submit
  exec env TARGET="$TARGET" LR="$LR" SEED="$SEED" WALL="$WALL" DTYPE="$DTYPE" EXTRA="$EXTRA" TAG="$TAG" PART="$PART" \
    bash "$REPO/hpc/race.sh" "ft_${RUN}_p${PART}" "$WALL" 16 -- \
    env INSIDE=1 TARGET="$TARGET" LR="$LR" SEED="$SEED" WALL="$WALL" DTYPE="$DTYPE" EXTRA="$EXTRA" TAG="$TAG" PART="$PART" \
    bash "$REPO/hpc/train.sh"
fi

h=${WALL%%:*}; m=${WALL##*:}
MAXMIN=$(( 10#$h * 60 + 10#$m - 15 ))
echo "run $RUN part $PART: --max-minutes $MAXMIN"
# shellcheck disable=SC2086
.venv/bin/python -m scripts.train_lora --target "$TARGET" --lr "$LR" --seed "$SEED" --dtype "$DTYPE" \
  --out "$OUT" --resume --max-minutes "$MAXMIN" --eval-dev $EXTRA
if .venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('$OUT/summary.json'))['finished'] else 1)"; then
  echo "run $RUN finished in part $PART"
else
  next=$((PART + 1))
  echo "run $RUN not finished; submitting part $next"
  env -u LSB_JOBID TARGET="$TARGET" LR="$LR" SEED="$SEED" WALL="$WALL" DTYPE="$DTYPE" EXTRA="$EXTRA" TAG="$TAG" \
    PART="$next" bash "$REPO/hpc/train.sh"
fi
