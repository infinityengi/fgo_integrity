# M06 — Headless Benchmark Matrix & Optional CLAIX Slurm Sweep

- **Status:** `mvp-done`
- **Depends on:** M03, M04 (and M05 for `M3_hybrid`).
- **Goal:** Run reproducible headless `.mcap` ablations (`M0`–`M3`), compute ATE/RPE, bounding rates, Stanford zones, detection delay, ROC/AUC, NLL/ECE, and document mandatory failure cases with Clopper-Pearson confidence intervals and autocorrelation-adjusted $n_{\text{eff}}$.

## MVP Exit Gate
- [x] Local 20-seed ablation matrix produces clean CSV/JSON summary (optional Parquet when `pyarrow` is installed, `D13`) + reproducible figure script (`scripts/plot_m06_results.py`).
- [x] Mandatory failure-mode plots generated (coordinated slow pull-off + LiDAR degeneracy; persistent fault $> L$; $< 5$ satellites) in `docs/assets/m06_failure_modes.svg`.

## Evidence (`2026-12-26`, `UrbanNav-HK Medium-Urban-1`)
- **366-job headless sweep (`364` evaluated + `2` `I8` repeatability probes):** Tier 1 (`8×4=32`), Tier 2 20-seed (`4×20×4=320`), Tier 3 failure modes (`3×4=12`), executed inside `fgo_integrity:dev` with per-core `taskset -c` pinning (`D13`).
- **Invariants:** `all_invariants_passed=True` (`0` `I3`/`I4`/`I5`/NaN violations across all 364 runs; both `I8` probes bit-identical on `.jsonl` and `.tum` SHA-256).
- **Headline results:**
  - Clean: `M3_hybrid` `5.92 m` H-RMSE (`96.7% H / 97.5% V`, `0` HMI @ `AL_H=15 m`) vs `M1_robust` `7.11 m`, `M2_araim` `16.59 m` (`4.2%`, `219` HMI), `M0_l2` `23.37 m`.
  - Pooled Tier 2 attacked (62,880 epochs): `M3_hybrid` `97.66%` H-cov (raw CI `[97.54, 97.77]%`, IPS `n_eff=5,951` `[97.24, 98.03]%`), `75` urban HMI vs `M2_araim` `5.13%` / `19,923` HMI.
  - Clean trajectory Gaussian NLL: `M3_hybrid` `NLL_H=10.38` / `NLL_V=5.10` vs `M2_araim` `1,943.00` / `2,562.54`.
  - Honest caveats: `0.0%` `M3_hybrid` availability at tight `AL_H=3 m`; normalized residual ROC `AUC=0.470` (`M3_hybrid`) vs `0.595` (`M2_araim`) due to sigma inflation; `jt25_*` profiles remain parametric escape hatches (`D11`).
- **Plots generated:** `docs/assets/m06_{ablation_matrix,stanford_grid,failure_modes,roc_calibration}.svg`.

## Reproducing Locally
```bash
uv run --no-sync python scripts/run_m06_benchmark.py --config configs/m06_benchmark.yaml --stage prepare
docker run --rm -v "$PWD:/ws" -w /ws fgo_integrity:dev \
  /usr/bin/python3 scripts/run_m06_benchmark.py --config configs/m06_benchmark.yaml --stage execute --workers 18
uv run --no-sync python scripts/run_m06_benchmark.py --config configs/m06_benchmark.yaml --stage evaluate --cleanup-traces
MPLCONFIGDIR=/tmp/matplotlib uv run --no-sync python scripts/plot_m06_results.py \
  --bench-dir runs/m06_bench --out-dir docs/assets --hybrid-config configs/m05_hybrid.yaml \
  --gt-tum data/mcap/urbannav_hk_medium/gt_enu.tum
```

## Escape Hatch
Complete and publish the **20-seed local benchmark** first; the 500-seed CLAIX Slurm array is strictly optional for tightening simulated tail bounds toward $10^{-4}\text{–}10^{-5}$. *(Activated per `D13`; `hpc/` scaffolded below.)*

## Stretch Goals
- [ ] Apptainer `.sif` build + `sbatch --array=0-499` sweep on RWTH CLAIX CPU nodes (`hpc/fgo_integrity.def`, `hpc/claix_sweep.sbatch`, and `hpc/README.md` scaffolded).
