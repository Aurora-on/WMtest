#!/usr/bin/env bash
#SBATCH --job-name=opr-P3-MPC
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:30:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/p3_mpc_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/p3_mpc_%j.log

set -euo pipefail
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/lehami_official_reproduction_20261029/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== [P3 Latent MPC] Starting 3-Seed Unknown-Friction MPC on $(hostname) at $(date) ==="
exec "$PY" -u "$ROOT/server_exp_p3_latent_mpc.py" "$@"
