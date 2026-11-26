#!/usr/bin/env bash
# Evaluation jobs on DTU HPC (Q08; adapter and bench modes Q12/Q13). Inside a GPU job, via hpc/race.sh:
#   bash hpc/race.sh eval_smoke 00:30 16 -- env MODE=vlm bash hpc/eval.sh
#   bash hpc/race.sh eval_lm_seed0 02:00 16 -- env MODE=adapter ADAPTER=results/<user>/adapters/lm_seed0/adapter TAG=lm_seed0 bash hpc/eval.sh
#   bash hpc/race.sh bench_base 06:00 16 -- env MODE=bench bash hpc/eval.sh
#   bash hpc/race.sh bench_lm_seed0 06:00 16 -- env MODE=bench ADAPTER=... TAG=lm_seed0 bash hpc/eval.sh
# MODE=vlm        run_vlm --smoke (Qwen loads, 37 states)
# MODE=behaviour  run_behaviour --smoke
# MODE=conflict   run_conflict
# MODE=adapter    Q12: run_vlm, run_conflict, run_behaviour with --adapter ADAPTER --tag TAG, in that order
#                 (behaviour reads the other two's tagged states)
# MODE=bench      Q13: MTVQA_TEST and MMStar via scripts.run_ft_benchmarks in the VLMEvalKit venv
#                 (BENCH_PY, default ~/q13_work/venv/bin/python); base model unless ADAPTER and TAG are set.
#                 BENCHMARKS="MMStar" runs one only.
set -euo pipefail
PY=.venv/bin/python
ad=()
if [ -n "${ADAPTER:-}" ] || [ -n "${TAG:-}" ]; then
  : "${ADAPTER:?ADAPTER and TAG go together}" "${TAG:?ADAPTER and TAG go together}"
  ad=(--adapter "$ADAPTER" --tag "$TAG")
fi
case "${MODE:?vlm|behaviour|conflict|adapter|bench}" in
  vlm) $PY -m scripts.run_vlm --smoke ;;
  behaviour) $PY -m scripts.run_behaviour --smoke ;;
  conflict) $PY -m scripts.run_conflict ;;
  adapter)
    [ ${#ad[@]} -gt 0 ] || { echo "MODE=adapter needs ADAPTER and TAG" >&2; exit 2; }
    $PY -m scripts.run_vlm "${ad[@]}"
    $PY -m scripts.run_conflict "${ad[@]}"
    $PY -m scripts.run_behaviour --tag "$TAG" --adapter "$ADAPTER" ;;
  bench)
    for b in ${BENCHMARKS:-MTVQA_TEST MMStar}; do
      "${BENCH_PY:-$HOME/q13_work/venv/bin/python}" -m scripts.run_ft_benchmarks --benchmark "$b" "${ad[@]}"
    done ;;
  *) echo "unknown MODE=$MODE" >&2; exit 2 ;;
esac
