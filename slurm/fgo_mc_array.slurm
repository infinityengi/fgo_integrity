#!/usr/bin/env bash
#SBATCH --job-name=fgo_mc
#SBATCH --array=0-499
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%A_%a.out

set -euo pipefail

# Template activated in M06.2 once headless C++ runner (fgo_bench_runner) is built.
echo "Task ${SLURM_ARRAY_TASK_ID}: configure WORK/fgo_integrity paths before submitting."
# apptainer run --bind "${WORK}/fgo_integrity/bags:/bags,${WORK}/fgo_integrity/results:/results" \
#   fgo.sif --index "${SLURM_ARRAY_TASK_ID}" --out "/results/run_${SLURM_ARRAY_TASK_ID}.parquet"
