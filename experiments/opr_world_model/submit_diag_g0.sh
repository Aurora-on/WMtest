#!/usr/bin/env bash
#SBATCH --job-name=opr-G0-diag
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/diag_g0_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/diag_g0_%j.log

set -euo pipefail
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== Starting G0 Zero-Training Diagnostics (Seed 0) on $(hostname) at $(date) ==="
"$PY" -u "$ROOT/test_opr_properties.py" > /dev/null
echo "Server float64 test_opr_properties.py PASSED"
exec "$PY" -u "$ROOT/server_diag_g0_seed0.py"
