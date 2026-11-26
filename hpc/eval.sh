#!/usr/bin/env bash
# Evaluation jobs on DTU HPC (Q08 creates it; Q12/Q13 fill in the adapter modes). Inside a GPU job:
#   bash hpc/race.sh eval_smoke 00:30 16 -- env MODE=vlm bash hpc/eval.sh
# MODE=vlm        run_vlm --smoke (Qwen loads, 37 states)
# MODE=behaviour  run_behaviour --smoke
# MODE=conflict   run_conflict
# MODE=bench      outside benchmarks (Q13 adds the command)
# ADAPTER, TAG: used by Q10/Q12 once the eval scripts take an adapter.
set -euo pipefail
PY=.venv/bin/python
case "${MODE:?vlm|behaviour|conflict|bench}" in
  vlm) $PY -m scripts.run_vlm --smoke ;;
  behaviour) $PY -m scripts.run_behaviour --smoke ;;
  conflict) $PY -m scripts.run_conflict ;;
  bench) echo "MODE=bench: added by Q13" >&2; exit 2 ;;
  *) echo "unknown MODE=$MODE" >&2; exit 2 ;;
esac
