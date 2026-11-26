#!/usr/bin/env bash
# Run one GPU job on whichever DTU GPU queue starts it first.
#
#   bash hpc/race.sh NAME WALL MEM_GB -- command and args...
#   e.g. bash hpc/race.sh c11 01:30 12 -- .venv/bin/python -m scripts.run_qwen_states
#
# LSF keeps a job in the one queue it was submitted to (`bsub -q "a b"` does not race). So this script
# submits one copy per queue. The first copy that starts takes a lock ($WORK/locks/NAME), cancels the other
# copies and runs the command from the repo root. The other copies exit at once if they start anyway.
# Queues: every GPU queue this account may use whose cards hold Qwen2.5-VL-3B (about 15 GB in float32,
# more for training): gpua100, gpua40, gpul40s. Not gpuv100: the venv's torch is built for CUDA 13,
# which has no kernels for V100 (sm_70: "no kernel image is available"). gpuh100 is
# refused for students ("User cannot use the queue"). Override with QUEUES="gpua100 gpul40s".
# Logs: hpc/logs/NAME_<jobid>.out/.err. The winner is written to $WORK/locks/NAME/winner.
# Rerun the same NAME: rm -rf "$WORK/locks/NAME" first.
set -euo pipefail
[ $# -ge 5 ] && [ "$4" = "--" ] || { sed -n '2,5p' "$0"; exit 2; }
NAME=$1 WALL=$2 MEM=$3; shift 4
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export WORK="${WORK:-$HOME/q02_work}"
QUEUES="${QUEUES:-gpua100 gpua40 gpul40s}"
mkdir -p "$REPO/hpc/logs" "$WORK/locks"
if bjobs -noheader -J "$NAME" 2>/dev/null | grep -q .; then echo "$NAME already queued:"; bjobs -J "$NAME"; exit 0; fi
[ -e "$WORK/locks/$NAME" ] && { echo "lock $WORK/locks/$NAME exists (a copy already ran); rm -rf it to rerun"; exit 1; }

CMD=$(printf '%q ' "$@")
JOB=$(mktemp "$WORK/locks/.${NAME}_XXXX.lsf")
cat > "$JOB" <<EOF
#!/bin/bash
#BSUB -J $NAME
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=${MEM}GB]"
#BSUB -W $WALL
#BSUB -o $REPO/hpc/logs/${NAME}_%J.out
#BSUB -e $REPO/hpc/logs/${NAME}_%J.err
set -uo pipefail
if ! mkdir "$WORK/locks/$NAME" 2>/dev/null; then
  echo "race $NAME: another copy already won (\$(cat "$WORK/locks/$NAME/winner" 2>/dev/null)); exiting"; exit 0
fi
echo "\$LSB_JOBID on queue \$LSB_QUEUE, host \$(hostname), \$(date)" > "$WORK/locks/$NAME/winner"
echo "race $NAME: won -> \$(cat "$WORK/locks/$NAME/winner")"
for id in \$(bjobs -noheader -o jobid -J $NAME 2>/dev/null); do [ "\$id" = "\$LSB_JOBID" ] || bkill "\$id" >/dev/null 2>&1; done
set -e
cd "$REPO"
export HF_HOME="$WORK/hf_cache" HF_HUB_OFFLINE=1 RESULTS_USER=\${RESULTS_USER:-uffe0520}
module load python3 2>/dev/null || true
unset PYTHONHOME PYTHONPATH   # DTU's python3 module sets these, which breaks .venv
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
start=\$(date +%s)
$CMD
echo "race $NAME: done in \$(( \$(date +%s) - start )) s"
EOF
for q in $QUEUES; do
  extra=()
  # a command-line -R replaces the script's -R lines, so repeat them in full
  [ "$q" = gpuv100 ] && extra=(-R "rusage[mem=${MEM}GB] span[hosts=1] select[gpu32gb]")
  bsub -q "$q" "${extra[@]}" < "$JOB" | sed "s/^/$q: /"
done
bjobs -J "$NAME"
