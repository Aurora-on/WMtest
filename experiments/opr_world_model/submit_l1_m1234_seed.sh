#!/usr/bin/env bash
#SBATCH --job-name=opr-L1-M1234
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:30:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/l1_m1234_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/l1_m1234_%j.log

set -euo pipefail
SEED="${1:?Usage: sbatch submit_l1_m1234_seed.sh <seed>}"
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== [L1 M1-M4] Starting seed=${SEED} on $(hostname) at $(date) ==="
"$PY" -u "$ROOT/server_exp_m2_seed0.py" \
  --seed "$SEED" \
  --tag m2_m4conserve \
  --w-flat 2.0 \
  --harm-steps 800 \
  --conserve-e

CKPT="$ROOT/results/exp_m2_seed0/seed_${SEED}_m2_m4conserve_wflat2.pt"

echo "=== [L1 M34] Running full Val-Long ablation on seed=${SEED} ==="
"$PY" -u "$ROOT/server_exp_m34_seed0.py" \
  --tag "m2_m4conserve_s${SEED}_w2" \
  --ckpt "$CKPT" \
  --readout-mode fd4

echo "=== [L1 M34] Running locked Test-* pass on seed=${SEED} ==="
"$PY" -u "$ROOT/server_exp_m34_seed0.py" \
  --tag "m2_m4conserve_s${SEED}_w2" \
  --ckpt "$CKPT" \
  --readout-mode fd4 \
  --final-only \
  --include-test

echo "=== [L1 M1-M4] Completed seed=${SEED} at $(date) ==="
