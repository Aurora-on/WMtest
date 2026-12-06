#!/usr/bin/env bash
#SBATCH --job-name=opr-L2-20k-parity
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=56G
#SBATCH --time=48:00:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/l2_parity_20k_%j.log
set -euo pipefail

ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

echo "[$(date -Is)] Starting L2 (20k-step 32D OPR-Parity Tier-2: puredamped b>0 + unstaged_all6, seeds 0 1 2) on $(hostname), GPU=$CUDA_VISIBLE_DEVICES"
exec "$PY" "$ROOT/long_l2_parity_tier2_20k.py" \
  --seeds 0 1 2 \
  --steps 20000 \
  --dae-steps 3500 \
  --cal-steps 600 \
  --checkpoint-every 1000 \
  --out "$ROOT/long_runs/l2_parity_tier2_20k"
