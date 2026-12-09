#!/usr/bin/env bash
#SBATCH --job-name=opr-M2-seed0
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/exp_m2_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/exp_m2_%j.log

set -euo pipefail
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== Starting M2 (Unified FD4 + Energy Flatness, Seed 0, Val-Long) on $(hostname) at $(date) ==="
"$PY" -u "$ROOT/test_opr_properties.py" > /dev/null
exec "$PY" -u "$ROOT/server_exp_m2_seed0.py" "$@"
