# M06 — Headless Benchmark Matrix & Optional CLAIX Slurm Sweep

- **Status:** `todo`
- **Depends on:** M03, M04 (and M05 for `M3_hybrid`).
- **Goal:** Run reproducible headless `.mcap` ablations (`M0`–`M3`), compute ATE/RPE, bounding rates, Stanford zones, detection delay, ROC/AUC, NLL/ECE, and document mandatory failure cases with Clopper-Pearson confidence intervals and autocorrelation-adjusted $n_{\text{eff}}$.

## MVP Exit Gate
- [ ] Local 20-seed ablation matrix produces clean Parquet summary + reproducible figure script.
- [ ] Mandatory failure-mode plots generated (coordinated slow pull-off + LiDAR degeneracy; persistent fault $> L$; $< 5$ satellites).

## Escape Hatch
Complete and publish the **20-seed local benchmark** first; the 500-seed CLAIX Slurm array is strictly optional for tightening simulated tail bounds toward $10^{-4}\text{–}10^{-5}$.

## Stretch Goals
- [ ] Apptainer `.sif` build + `sbatch --array=0-499` sweep on RWTH CLAIX CPU nodes.
