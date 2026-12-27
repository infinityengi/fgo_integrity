# M06 — Headless Benchmark Matrix & Optional CLAIX Slurm Sweep

- **Status:** `verified` (`M06.1` 366-job matrix + `M06.2` 1,002-job local 500-seed sweep + `D16`/`D17` Mong Kok, Whampoa, live-RF FGI JT25, Tokyo Odaiba/Shinjuku & real Velodyne suites)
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
- [x] Local **500-seed tail-bound sweep** (`M06.2`, `configs/m06_benchmark_500seed.yaml`): `1,002` jobs (`500` `broadband_jam` + `500` `gradual_pulloff` val-jittered + `2` `I8` probes = **`786,000` real `M3_hybrid` epochs**) executed locally across `18` `taskset -c` pinned cores in `50.1 min` (`failed=0`, `I3=0, I4=0, I5=0, NaN=0`, both `I8` probes bit-identical). `broadband_jam` achieves `98.363%` H-cov / **`0` HMI** (95% upper bound **`7.62e-6` raw / `2.52e-5` IPS `n_eff`**); `gradual_pulloff` achieves `94.259%` H-cov (`1,908` HMI, `5.04e-3` raw upper bound). Plot: `docs/assets/m06_tail_bounds_500seed.svg`.
- [x] Real-world OOD & live-RF verification suite (`D16`): held-out Mong Kok (`20/20`, `I8` bit-exact, `I3=I4=I5=NaN=0`), live-RF FGI Jammertest 2025 (`1.4.6`/`3.1.3`/`2.2.5`, `--use-imu 0`, `M3_hybrid` `0` HMI / `0.0%` avail, `M2_araim` crash on `jam_146`), and Tokyo Odaiba zero-shot (`4/4`, `M3_hybrid` `99.4%` H-cov / `0` HMI₁₅). Plot: `docs/assets/m08_ood_and_jt25_verified.svg`.
- [x] Multi-canyon OOD & real Velodyne HDL-32E suite (`D17`): held-out Whampoa (`Deep-Urban-1`, `9/9`, `I8` bit-exact), Tokyo Shinjuku zero-shot (`4/4`, `M3_hybrid` `97.9%` H-cov / `0` HMI₁₅), and `UrbanNav-HK-Data20190428` real Velodyne 10 Hz chained ICP ablation (`7/7`, `467/467` scans, `r=0.997`, `54/54` degen rejected); all `20/20` runs pass `I3=I4=I5=NaN=0`. Plot: `docs/assets/m09_whampoa_shinjuku_lidar.svg`.
- [ ] Optional Apptainer `.sif` build + `sbatch --array=0-499` sweep on RWTH CLAIX CPU nodes (`hpc/` scaffolded; skipped per user direction in favor of local 500-seed workstation sweep).
