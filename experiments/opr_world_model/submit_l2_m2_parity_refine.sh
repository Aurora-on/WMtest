#!/usr/bin/env bash
#SBATCH --job-name=opr-L2-M2Par
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/l2_m2par_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/l2_m2par_%j.log

set -euo pipefail
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== [L2 M1-M4 Parity Refine] Starting 3-Seed Frozen-Encoder Parity Stage-2 on $(hostname) at $(date) ==="
exec "$PY" -u "$ROOT/server_exp_l2_m2_parity_refine.py" "$@"
