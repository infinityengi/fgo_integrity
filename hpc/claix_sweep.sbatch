#!/usr/bin/env bash
#SBATCH --job-name=fgo_integrity_m06
#SBATCH --account=rwth_replace_me
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --array=0-499
#SBATCH --output=runs/m06_claix/logs/slurm_%A_%a.out
#SBATCH --error=runs/m06_claix/logs/slurm_%A_%a.err

# Optional M06.2 CLAIX Slurm array template (scaffolded; not yet executed).
# See hpc/README.md for container build, prepare, array submit, and evaluate steps.

set -euo pipefail

REPO_DIR="${FGO_REPO_DIR:-$PWD}"
SIF_IMAGE="${FGO_SIF_IMAGE:-$REPO_DIR/hpc/fgo_integrity.sif}"
CONFIG_PATH="${FGO_BENCH_CONFIG:-configs/m06_benchmark.yaml}"
NUM_SHARDS="${SLURM_ARRAY_TASK_COUNT:-500}"
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-0}"

# Each worker is automatically pinned to 1 CPU via `taskset -c` inside
# scripts/run_m06_benchmark.py so GTSAM/oneTBB does not oversubscribe cores.
export OMP_NUM_THREADS=1
export TBB_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$REPO_DIR/runs/m06_claix/logs"

apptainer exec --bind "$REPO_DIR:/ws" --pwd /ws "$SIF_IMAGE" \
  /usr/bin/python3 scripts/run_m06_benchmark.py \
    --config "$CONFIG_PATH" \
    --stage execute \
    --workers "${SLURM_CPUS_PER_TASK:-16}" \
    --shard-index "$SHARD_INDEX" \
    --num-shards "$NUM_SHARDS"
