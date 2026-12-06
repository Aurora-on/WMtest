#!/usr/bin/env bash
#SBATCH --job-name=opr-L3-15k-cartpole
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=56G
#SBATCH --time=48:00:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/l3_cartpole_15k_%j.log
set -euo pipefail

ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

echo "[$(date -Is)] Starting L3 (15k-step 24D Anisotropic Cart-Pole: SepH vs Scalar vs Cayley r=1,2, seeds 0 1 2) on $(hostname), GPU=$CUDA_VISIBLE_DEVICES"
exec "$PY" "$ROOT/long_l3_anisotropic_cartpole_20k.py" \
  --seeds 0 1 2 \
  --pix-steps 15000 \
  --cons-steps 6000 \
  --dae-steps 3500 \
  --port-steps 4000 \
  --n-train-groups 160 \
  --n-test-groups 48 \
  --checkpoint-every 1000 \
  --out "$ROOT/long_runs/l3_anisotropic_cartpole_15k"
