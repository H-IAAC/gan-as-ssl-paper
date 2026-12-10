#!/usr/bin/env bash
# Runs every experiment of the paper, 5 repetitions each, then rebuilds Results.html.
#
#   bash scripts/run_all.sh              # run everything (days of GPU time, see docs/03)
#   bash scripts/run_all.sh --dry-run    # only generate the execution plans and show the counts
#   ONLY=stage3_tfc_with_gan_encoders bash scripts/run_all.sh   # a single stage
#   REPS="0 1" bash scripts/run_all.sh                          # fewer repetitions
#
# It is safe to stop (Ctrl+C) and start again: finished executions are skipped.
# If a session was killed hard, add --reset-running (see docs/03_running_experiments.md).
#
# Same variables as run_experiment.sh (WORKSPACE, RUNS_DIR, CUDA_VISIBLE_DEVICES, NUM_CPUS, WORKERS...).
set -euo pipefail

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${WORKSPACE:-$(dirname "$PAPER_DIR")}"
export WORKSPACE
RUNS_DIR="${RUNS_DIR:-$WORKSPACE/paper_runs}"
export RUNS_DIR
REPS="${REPS:-0 1 2 3 4}"
ONLY="${ONLY:-}"
EXTRA=()
for a in "$@"; do
  case "$a" in
    --dry-run) EXTRA+=(--plan-only) ;;
    --reset-running) EXTRA+=(--reset-running) ;;
    *) echo "unknown option $a"; exit 1 ;;
  esac
done

# stage | experiments CSV | run name prefix
# (the original run names used in the paper are listed in docs/03_running_experiments.md)
PLANS=(
  "stage1_lfr|experiments.csv|run_lfr"
  "stage2_tfc_and_gans|experiments.csv|run_tfc_and_gans"
  "stage3_tfc_with_gan_encoders|experiments_tfc_tcgan.csv|run_tfc_tcgan"
  "stage3_tfc_with_gan_encoders|experiments_tfc_ttsgan.csv|run_tfc_ttsgan"
  "stage3_tfc_with_gan_encoders|experiments_gan_time_encoders.csv|run_gan_time_encoders"
  "stage3_tfc_with_gan_encoders|experiments_tfc_cnnpf_time_encoders.csv|run_tfc_cnnpf_time_encoders"
)

for entry in "${PLANS[@]}"; do
  IFS='|' read -r stage csv prefix <<<"$entry"
  [ -n "$ONLY" ] && [ "$ONLY" != "$stage" ] && continue
  for rep in $REPS; do
    echo; echo "=================== $stage / $csv / repetition $rep ==================="
    bash "$PAPER_DIR/scripts/run_experiment.sh" "$stage" "$csv" "${prefix}_${rep}" "${EXTRA[@]+"${EXTRA[@]}"}"
  done
done

if [ "${#EXTRA[@]}" -eq 0 ] || [[ " ${EXTRA[*]} " != *" --plan-only "* ]]; then
  echo; echo "=================== aggregating results ==================="
  python "$PAPER_DIR/scripts/build_results.py" \
    --plans "$RUNS_DIR"/*/configs/generated_executions_*.csv \
    --out-dir "$RUNS_DIR/results"
fi
