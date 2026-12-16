#!/usr/bin/env bash
#SBATCH --job-name=opr-c2-s2
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/c2_s2_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/c2_s2_%j.log

set -euo pipefail
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== Starting Stage-2 C2 Job ($*) on $(hostname) at $(date) ==="
"$PY" -u "$ROOT/test_opr_properties.py" > /dev/null
echo "test_opr_properties.py PASSED"
exec "$PY" -u "$ROOT/server_exp_c1a_seed0.py" "$@"
