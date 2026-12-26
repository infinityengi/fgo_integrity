# RWTH CLAIX HPC Scaffolding (`M06.2` — Optional Stretch Goal)

> **Status:** Scaffolded only. Per the `M06` Escape Hatch in [`docs/roadmap/EXECUTION_PLAN.md`](../docs/roadmap/EXECUTION_PLAN.md), the local 20-seed benchmark (`M06.1`) is executed and published first; the 500-seed CLAIX Slurm array is strictly optional for tightening simulated tail bounds toward `1e-4`–`1e-5`.

## 1. Build the Apptainer Image

```bash
apptainer build hpc/fgo_integrity.sif hpc/fgo_integrity.def
```

## 2. Build `fgo_integrity_core` Inside the Container

```bash
apptainer exec --bind "$PWD:/ws" --pwd /ws/ros2_ws hpc/fgo_integrity.sif \
  bash -lc 'source /opt/ros/jazzy/setup.sh && colcon build --cmake-args -DFGO_WITH_GTSAM=ON -DBUILD_TESTING=ON'
```

## 3. Prepare Traces & Sharded Job Manifest (Once)

Use a 500-seed config derived from `configs/m06_benchmark.yaml`, then run:

```bash
uv run --no-sync python scripts/run_m06_benchmark.py \
  --config configs/m06_benchmark_500seed.yaml \
  --stage prepare
```

## 4. Submit Slurm Array (500 Shards)

Update `#SBATCH --account=` in `hpc/claix_sweep.sbatch`, then:

```bash
FGO_BENCH_CONFIG=configs/m06_benchmark_500seed.yaml sbatch hpc/claix_sweep.sbatch
```

Each task runs with `OMP_NUM_THREADS=1 TBB_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to avoid thread oversubscription.

## 5. Aggregate & Verify Invariants (`I3`/`I4`/`I5`/`I8`)

```bash
uv run --no-sync python scripts/run_m06_benchmark.py \
  --config configs/m06_benchmark_500seed.yaml \
  --stage evaluate \
  --cleanup-traces
```
