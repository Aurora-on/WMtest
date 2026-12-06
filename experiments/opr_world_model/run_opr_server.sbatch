#!/bin/bash
#SBATCH --job-name=opr-wm-suite
#SBATCH --partition=compute
#SBATCH --cpus-per-task=24
#SBATCH --mem=18G
#SBATCH --time=02:30:00
#SBATCH --array=0-9
#SBATCH --output=logs/opr_%A_%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=12
export MKL_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

DP_PY="/home/weizhixin/ssd/damped_pendulum_profile_20261028/.venv/bin/python"
LH_PY="/home/weizhixin/ssd/lehami_official_reproduction_20261029/.venv/bin/python"

case "$SLURM_ARRAY_TASK_ID" in
  0)
    exec "$DP_PY" server_dpbench_suite.py --mode staged --q-dim 16 --seed 0 --threads 12 --device cpu --out results/dp_staged_d16_s0
    ;;
  1)
    exec "$DP_PY" server_dpbench_suite.py --mode staged --q-dim 16 --seed 1 --threads 12 --device cpu --out results/dp_staged_d16_s1
    ;;
  2)
    exec "$DP_PY" server_dpbench_suite.py --mode staged --q-dim 16 --seed 2 --threads 12 --device cpu --out results/dp_staged_d16_s2
    ;;
  3)
    exec "$DP_PY" server_dpbench_suite.py --mode staged --q-dim 32 --seed 0 --threads 12 --device cpu --out results/dp_staged_d32_s0
    ;;
  4)
    exec "$DP_PY" server_dpbench_suite.py --mode parity_puredamped --q-dim 16 --seed 0 --threads 12 --device cpu --out results/dp_puredamped_d16_s0
    ;;
  5)
    exec "$DP_PY" server_dpbench_suite.py --mode parity_puredamped --q-dim 16 --seed 1 --threads 12 --device cpu --out results/dp_puredamped_d16_s1
    ;;
  6)
    "$DP_PY" server_dpbench_suite.py --mode parity_puredamped --q-dim 16 --seed 2 --threads 12 --device cpu --out results/dp_puredamped_d16_s2
    exec "$DP_PY" server_dpbench_suite.py --mode unstaged_all6 --q-dim 16 --seed 0 --threads 12 --device cpu --out results/dp_unstaged_all6_d16_s0
    ;;
  7)
    exec "$DP_PY" server_anisotropic_cartpole.py --seeds 0 1 2 --threads 12 --out results/anisotropic_cartpole
    ;;
  8)
    exec "$LH_PY" server_lehami_five_env.py --part ckpts --threads 12 --out results/lehami_five_env
    ;;
  9)
    exec "$LH_PY" server_lehami_five_env.py --part e2e64 --threads 12 --out results/lehami_five_env
    ;;
  *)
    echo "Unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2
    exit 1
    ;;
esac
