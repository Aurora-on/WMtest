#!/usr/bin/env bash
#SBATCH --job-name=opr-M5-v2
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/m5_v2_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/m5_v2_%j.log

set -euo pipefail
SEED="${1:?Usage: sbatch submit_m5_v2_seed.sh <seed> [extra_args...]}"
shift
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== [M5-L3-v2] Starting seed=${SEED} ($*) on $(hostname) at $(date) ==="
exec "$PY" -u "$ROOT/server_exp_m5_l3_seed0.py" \
  --seed "$SEED" \
  --cons-steps 1600 \
  --port-steps 2000 \
  --w-flat 2.0 \
  --include-test \
  "$@"
