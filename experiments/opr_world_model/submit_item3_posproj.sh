#!/usr/bin/env bash
#SBATCH --job-name=opr-item3-posproj
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/item3_posproj_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/item3_posproj_%j.log

set -euo pipefail
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== [Item 3] Starting Position Projection Pre-Check + Stage-2 Training on $(hostname) at $(date) ==="
"$PY" -u "$ROOT/test_opr_properties.py" > /dev/null
echo "test_opr_properties.py PASSED"

exec "$PY" -u "$ROOT/server_item3_posproj_seed0.py" "$@"
