#!/usr/bin/env bash
# Runs ONE execution plan: one experiments CSV x one repetition.
# This is the generalized version of the experiment_setup.sh files used for the paper.
#
#   bash scripts/run_experiment.sh <stage> <experiments_csv> <run_name> [--plan-only] [--reset-running]
#
# Example (first repetition of TFC with the TCGAN encoder):
#   bash scripts/run_experiment.sh stage3_tfc_with_gan_encoders experiments_tfc_tcgan.csv \
#        run_tfc_tcgan_0
#
# What it does:
#   1. execution_planner.py  experiments CSV + overrides + base_configs  ->  generated_executions_<run>.csv
#      (skipped if that file already exists, so re-running the command RESUMES the run)
#   2. ray start --head      local Ray cluster using the GPUs in CUDA_VISIBLE_DEVICES
#   3. submit_it.py          runs every row of the plan, respecting dependencies
#                            (pretrain -> finetune/supervised -> evaluate) and writing the
#                            status of each row back into the plan CSV
#
# Outputs:  $RUNS_DIR/<stage>/configs/generated_executions_<run>.csv   (plan + status)
#           $RUNS_DIR/<stage>/logs/<run>/<uid>/final/                  (checkpoints, metrics)
#
# Environment variables:
#   WORKSPACE             folder with gan-as-ssl-paper/, standardized_view/, CPC_daghar_data/
#   RUNS_DIR              where plans and logs go            (default: $WORKSPACE/paper_runs)
#   SEED                  seed passed to every execution     (default: 46, as in the paper)
#   CUDA_VISIBLE_DEVICES  GPUs to use                        (default: 0)
#   NUM_GPUS              GPUs given to Ray                  (default: number of ids in CUDA_VISIBLE_DEVICES)
#   NUM_CPUS              CPUs given to Ray = max parallel executions (default: 4)
#   WORKERS               -w of submit_it.py; each execution reserves 1/WORKERS of a GPU (default: 6)
#   RAY_PORT              (default: 6379)
#
# Before starting Ray, sensitive variables (tokens, keys, e-mails) are removed from the
# environment by scripts/safe_env.sh, so they are not saved in the run logs.
set -euo pipefail

if [ $# -lt 3 ]; then
  sed -n '2,13p' "$0"; exit 1
fi
STAGE="$1"; EXP_CSV="$2"; RUN="$3"; shift 3
PLAN_ONLY=0; RESET_RUNNING=0
for a in "$@"; do
  case "$a" in
    --plan-only) PLAN_ONLY=1 ;;
    --reset-running) RESET_RUNNING=1 ;;
    *) echo "unknown option $a"; exit 1 ;;
  esac
done

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${WORKSPACE:-$(dirname "$PAPER_DIR")}"
RUNS_DIR="${RUNS_DIR:-$WORKSPACE/paper_runs}"
SEED="${SEED:-46}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NUM_GPUS="${NUM_GPUS:-$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")}"
NUM_CPUS="${NUM_CPUS:-4}"
WORKERS="${WORKERS:-6}"
RAY_PORT="${RAY_PORT:-6379}"

STAGE_CFG="$PAPER_DIR/experiments/$STAGE"
BENCH="$PAPER_DIR/benchmarks"   # runner vendored from Minerva-Exps
OUT="$RUNS_DIR/$STAGE"
PLAN="$OUT/configs/generated_executions_${RUN}.csv"

[ -f "$STAGE_CFG/$EXP_CSV" ] || { echo "Not found: $STAGE_CFG/$EXP_CSV"; exit 1; }
[ -f "$BENCH/execution_planner.py" ] || { echo "Experiment runner not found at $BENCH"; exit 1; }
mkdir -p "$OUT/configs" "$OUT/logs"

# The data paths in base_configs are relative to gan-as-ssl-paper/benchmarks: always run from there.
cd "$BENCH"

# 1. Execution plan ---------------------------------------------------------
if [ -f "$PLAN" ]; then
  echo "[plan] $PLAN already exists -> resuming (completed rows are skipped, failed rows are retried)"
else
  echo "[plan] generating $PLAN (takes ~1 min)"
  python execution_planner.py \
    --executions_path "$STAGE_CFG/$EXP_CSV" \
    --base_configs_path "$PAPER_DIR/base_configs" \
    --overrides_path "$STAGE_CFG/overrides" \
    --db_file "$PLAN" \
    --log_dir "$OUT/logs/$RUN" \
    --seed "$SEED"
fi

if [ "$RESET_RUNNING" = "1" ]; then
  # Rows left as "running" by an interrupted/crashed session are never re-run by submit_it.py.
  python - "$PLAN" <<'EOF'
import sys, pandas as pd
p = sys.argv[1]; df = pd.read_csv(p)
n = (df["execution/status"] == "running").sum()
df.loc[df["execution/status"] == "running", "execution/status"] = "unknown"
df.to_csv(p, index=False); print(f"[reset] {n} 'running' rows set back to 'unknown'")
EOF
fi

status() {
  python - "$PLAN" <<'EOF'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1])
print("[status]", df["execution/status"].value_counts().to_dict(), f"(total {len(df)})")
EOF
}
status
[ "$PLAN_ONLY" = "1" ] && exit 0

# 2. Ray ----------------------------------------------------------------------
# Ray workers inherit this environment and minerva may save it in every run_*.yaml:
# drop tokens, keys and e-mails first (names only are printed). See scripts/safe_env.sh.
# shellcheck source=safe_env.sh
source "$PAPER_DIR/scripts/safe_env.sh"
# submit_it.py keeps its state in /tmp/experiments.sqlite: never run two submissions at once.
if pgrep -f "submit_it.py" >/dev/null; then
  echo "Another submit_it.py is running on this machine. Wait for it to finish."; exit 1
fi
NODE_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"; NODE_IP="${NODE_IP:-127.0.0.1}"
ray stop --force >/dev/null 2>&1 || true
ray start --head --node-ip-address="$NODE_IP" --port="$RAY_PORT" \
  --num-cpus="$NUM_CPUS" --num-gpus="$NUM_GPUS" --include-dashboard=true
trap 'ray stop --force >/dev/null 2>&1 || true' EXIT

# 3. Run ----------------------------------------------------------------------
echo "[run] dashboard: http://$NODE_IP:8265   plan: $PLAN"
python submit_it.py "$PLAN" -w "$WORKERS" --use-ray --ray-address "$NODE_IP:$RAY_PORT"
status
