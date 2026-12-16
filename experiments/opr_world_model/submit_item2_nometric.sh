#!/usr/bin/env bash
#SBATCH --job-name=opr-item2-nomet
#SBATCH --partition=compute
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/item2_nometric_%j.log
#SBATCH --error=/home/weizhixin/ssd/opr_wm_20261202/long_runs/logs/item2_nometric_%j.log

set -euo pipefail
ROOT=/home/weizhixin/ssd/opr_wm_20261202
PY=/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python
S1_OUT="$ROOT/long_runs/l1_nometric_staged_20k"
RES_OUT="$ROOT/results/exp_item0_3_seed0"
cd "$ROOT"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1

echo "=== [Item 2] Verifying test_opr_properties.py on $(hostname) at $(date) ==="
"$PY" -u "$ROOT/test_opr_properties.py" > /dev/null
echo "test_opr_properties.py PASSED"

echo "=== [Item 2 Stage 1] Training 20,000 steps from scratch with metric_enabled=False (seed=0) ==="
"$PY" -u "$ROOT/long_l1_dpbench_staged_20k.py" \
  --seeds 0 \
  --steps 20000 \
  --no-metric \
  --stage1-only \
  --checkpoint-every 1000 \
  --out "$S1_OUT"

echo "=== [Item 2 Stage 2] Training common C1a recipe (800 steps, jacobian_proj, w_jac=0.003) + Val-Long eval ==="
exec "$PY" -u "$ROOT/server_exp_c1a_seed0.py" \
  --seed 0 \
  --tag item2_nometric_wjac0003 \
  --s1-dir "$S1_OUT" \
  --no-metric \
  --transverse-mode jacobian_proj \
  --w-jac 0.003 \
  --horizons 24 32 44 \
  --harm-steps 800 \
  --dae-steps 3500 \
  --w-flat 2.0 \
  --lr 2e-4 \
  --out "$RES_OUT"
