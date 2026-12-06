#!/usr/bin/env bash
#SBATCH --job-name=opr-L4-100ep-5env
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=56G
#SBATCH --time=48:00:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/l4_five_env_100ep_%j.log
set -euo pipefail

ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/lehami_official_reproduction_20261029/.venv/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

echo "[$(date -Is)] Starting L4 (100-epoch / 15k-step End-to-End 64x64 Five-Env LeHami vs OPR, seeds 0 1 2) on $(hostname), GPU=$CUDA_VISIBLE_DEVICES"
exec "$PY" "$ROOT/long_l4_five_env_100ep.py" \
  --envs mass_spring pendulum_multi_v2 cart_pole pendulum_swingup two_body_dm_dt02 \
  --seeds 0 1 2 \
  --pix-steps 15000 \
  --harm-steps 3500 \
  --dae-steps 3000 \
  --checkpoint-every 1500 \
  --out "$ROOT/long_runs/l4_five_env_100ep"
