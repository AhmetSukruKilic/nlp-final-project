#!/usr/bin/env bash
# One command for Q02 on DTU HPC. Run it on the login node, from the repo root:
#   bash hpc/go_q02.sh
# It sets up what is missing (first time: about 20 to 40 minutes of downloads), then submits the GPU job
# and tells you how to watch it. Safe to run again: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }

# 1. Where the big files go (scratch, not home).
if [ -z "${WORK:-}" ]; then
  for guess in "/work3/$USER" "/work1/$USER"; do
    if [ -d "$guess" ] && [ -w "$guess" ]; then WORK="$guess"; break; fi
  done
fi
[ -n "${WORK:-}" ] || fail "no scratch folder found. Run again as: WORK=/path/to/your/scratch bash hpc/go_q02.sh"
export WORK
say "scratch folder: $WORK"

command -v bsub >/dev/null || fail "bsub not found. Run this on the HPC login node (ssh $USER@login.hpc.dtu.dk), not on your Mac."
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || fail "run this from inside the nlp-final-project folder."
grep -q '"fr", "ru", "ar", "ja"' scripts/run_vlm.py \
  || fail "this checkout has the old 4-language code. Run: git fetch && git checkout uffe0520/q02-code"

# 2. Setup, only if something is missing.
if [ ! -x .venv/bin/python ] || [ ! -d "$WORK/hf_cache/hub/models--Qwen--Qwen2.5-VL-3B-Instruct" ]; then
  say "first-time setup (packages, fonts, photos, Qwen weights). This takes a while."
  bash hpc/setup.sh
else
  say "setup already done, skipping"
fi

# 3. Do not submit twice.
if bjobs -J q02_seven_langs 2>/dev/null | grep -q q02_seven_langs; then
  say "a q02 job is already queued or running:"
  bjobs -J q02_seven_langs
  exit 0
fi

# 4. Submit. QUEUE=gpuv100 bash hpc/go_q02.sh picks another queue (needs a 32 GB card).
mkdir -p hpc/logs
QUEUE="${QUEUE:-gpua100}"
say "submitting to queue $QUEUE"
bsub -q "$QUEUE" -env "all" < hpc/q02.lsf

cat <<EOF

== submitted. Useful commands:
  bjobs                         # PEND = waiting for a GPU, RUN = running, gone = finished
  bpeek -J q02_seven_langs      # live output while it runs
  tail -n 30 hpc/logs/q02_*.out # the log after it ends; the last line should be "q02 done"
  bkill -J q02_seven_langs      # cancel

When it says "q02 done", go back to your Mac and run:  bash hpc/fetch_q02.sh
EOF
