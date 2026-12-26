# RWTH CLAIX Playbook (`slurm/README.md`)

Large-scale Monte Carlo integrity sweeps (`M06.2`, optional) run headless inside Apptainer on CLAIX CPU nodes without ROS 2 DDS overhead.

## Workflow (once M02–M04 C++ runner is complete)

1. Build `fgo.sif` from `docker/Dockerfile` or an Apptainer definition file.
2. Upload converted `.mcap` test bags to `$WORK/fgo_integrity/bags/`.
3. Submit the array job:
   ```bash
   sbatch slurm/fgo_mc_array.slurm
   ```
4. Aggregate Parquet shards locally and compute Clopper-Pearson confidence intervals accounting for autocorrelation-adjusted $n_{\text{eff}}$.
