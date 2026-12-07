#!/bin/bash
#SBATCH --job-name=opr-P1-diag
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/p1_diag_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/p1_diag_%j.log

set -euo pipefail
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
cd /home/weizhixin/ssd/opr_wm_20261202

echo "=== Starting P1 Zero-Retraining Diagnostics on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python -u server_p1_diagnostics_and_ablations.py
echo "=== Finished P1 Diagnostics at $(date) ==="
