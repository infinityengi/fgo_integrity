# Evaluation Results (`M00` Synthetic & `M06` Real-Data)

## Part I — Real-Data Benchmark Results (`M06` · `UrbanNav-HK Medium-Urban-1`)

> **Scope & Honest Caveats (`D11`, `D12`, `D13`):** All figures and tables below come from the **366-job headless C++20/GTSAM 4.3.0 sweep** (`364` evaluated runs + `2` `I8` repeatability probes) on real `UrbanNav-HK Medium-Urban-1` (`786` epochs, u-blox F9P + Xsens IMU, NovAtel SPAN-CPT GT). Key caveats:
> 1. `val [145, 360] s` is an **intra-route temporal holdout** (`>= 15 s` guards), not yet a geographically distinct canyon (Mong Kok remains held out in `test`, `I6`).
> 2. `jt25_broadband_ramp` and `jt25_meaconing_pulloff` are labeled `parametric_escape_hatch` (`D11`) pending raw FGI Jammertest 2025 SBF/RINEX download.
> 3. Summaries are emitted as CSV + JSON in pure NumPy/SciPy (`pyarrow` is not installed in host `.venv`; Parquet is written conditionally when present, `D13`).
> 4. **All hard invariants passed** across all `364` runs (`I3=0`, `I4=0`, `I5=0`, `NaN=0`) and both `I8` repeatability probes matched bit-for-bit on `.jsonl` and `.tum` SHA-256.

### 1. Ablation Matrix (Tier 1 Canonical + Tier 2 20-Seed)

![M06 Real-Data Ablation Matrix](assets/m06_ablation_matrix.svg)

#### Tier 1 Canonical Matrix (`8` Scenarios × `4` Variants, Seed `42`)

| Scenario | `M0_l2` H-RMSE | `M1_robust` H-RMSE | `M2_araim` H-RMSE (CovH / HMI₁₅) | `M3_hybrid` H-RMSE (H-med / V-RMSE) | `M3_hybrid` HPL med | `M3_hybrid` CovH / CovV (IPS `n_eff`) | `M3_hybrid` HMI₁₅ / Delay |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero_attack` | 23.37 m | 7.11 m | 16.59 m (4.2% / 219) | **5.92 m** (4.16 m / 12.94 m) | 10.58 m | 96.7% / 97.5% (86) | **0** / — |
| `broadband_jam` | 22.96 m | 7.09 m | 16.66 m (4.3% / 214) | **6.15 m** (4.63 m / 12.10 m) | 11.79 m | 98.3% / 99.2% (233) | **0** / 15.0 s |
| `swept_jam` | 23.03 m | 6.89 m | 17.05 m (2.8% / 241) | **6.56 m** (4.48 m / 12.41 m) | 12.26 m | 99.0% / 99.2% (323) | **0** / 25.0 s |
| `instant_jump` | 23.88 m | 6.58 m | 17.32 m (6.6% / 235) | **6.30 m** (4.54 m / 17.04 m) | 10.88 m | 96.4% / 96.3% (99) | **0** / 16.0 s |
| `gradual_pulloff` | 24.14 m | 7.08 m | 21.23 m (2.7% / 383) | **6.34 m** (4.60 m / 16.02 m) | 10.85 m | 96.6% / 96.6% (125) | **0** / 13.0 s |
| `clock_push` | 23.37 m | 6.95 m | 16.59 m (4.2% / 219) | **5.87 m** (4.13 m / 12.98 m) | 10.81 m | 97.1% / 97.5% (77) | **0** / 13.0 s |
| `jt25_broadband_ramp`* | 23.24 m | 7.74 m | 17.48 m (5.6% / 241) | **6.35 m** (4.64 m / 9.82 m) | 12.93 m | 99.0% / 99.2% (323) | **0** / 9.0 s |
| `jt25_meaconing_pulloff`* | 23.48 m | 7.47 m | 17.20 m (2.0% / 225) | **7.44 m** (5.33 m / 13.66 m) | 10.87 m | 93.4% / 96.9% (92) | 1 / 10.0 s |

*`*` `jt25_*` profiles use `calibration_source: parametric_escape_hatch` (`D11`).*

#### Tier 2 20-Seed Monte Carlo Matrix (`seeds 0..19`, Mean `[95% Student-t CI]`)

| Scenario (`n=20`) | `M0_l2` H-RMSE | `M1_robust` H-RMSE | `M2_araim` H-RMSE / CovH / HMI₁₅ | `M3_hybrid` H-RMSE | `M3_hybrid` CovH (IPS `n_eff`) | `M3_hybrid` HMI₁₅ / Delay |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `broadband_jam` | 23.01 `[22.98, 23.05]` | 7.20 `[6.99, 7.41]` | 16.64 `[16.54, 16.74]` / 5.9% / 218.4 | **6.61** `[6.42, 6.80]` | **98.4%** `[98.3, 98.4]` (235) | **0.0** / 32.2 s |
| `swept_jam` | 22.99 `[22.95, 23.03]` | 6.70 `[6.60, 6.79]` | 16.74 `[16.55, 16.93]` / 5.8% / 229.9 | **6.34** `[6.27, 6.40]` | **99.0%** `[99.0, 99.0]` (323) | **0.0** / 18.6 s |
| `jt25_broadband_ramp`* | 23.19 `[23.11, 23.28]` | 7.52 `[7.29, 7.76]` | 17.30 `[17.10, 17.50]` / 6.5% / 243.9 | **6.32** `[6.19, 6.45]` | **99.0%** `[99.0, 99.0]` (323) | **0.0** / 17.1 s |
| `gradual_pulloff` | 23.91 `[23.88, 23.93]` | 7.31 `[7.24, 7.38]` | 19.21 `[18.36, 20.06]` / 2.4% / 303.9 | **6.87** `[6.69, 7.04]` | **94.3%** `[93.7, 94.9]` (77) | **3.8** / 14.4 s |

### 2. Real-Data Stanford Integrity Grid (`AL_H = 15 m` Urban vs `3 m` Tight)

![M06 Real-Data Stanford Integrity Grid](assets/m06_stanford_grid.svg)

| Pooled Subset | Variant | `n` (IPS `n_eff`) | CovH (raw 95% CP / `n_eff` 95% CP) | Urban `AL=15 m`: Avail / HMI | Tight `AL=3 m`: Avail / HMI |
| :--- | :--- | ---: | :---: | :---: | :---: |
| Clean (`zero_attack`) | `M2_araim` | 786 (105.7) | 4.20% (`[2.91, 5.85]` / `[1.26, 9.98]`) | 99.9% / 219 | 72.9% / 511 |
| Clean (`zero_attack`) | `M3_hybrid` | 786 (85.6) | **96.69%** (`[95.19, 97.83]` / `[90.38, 99.36]`) | 78.4% / **0** | 0.0% / 0 |
| Tier 2 Attacked (80 runs) | `M2_araim` | 62,880 (5,981.3) | 5.13% (`[4.96, 5.31]` / `[4.59, 5.72]`) | 99.1% / 19,923 | 70.1% / 39,315 |
| Tier 2 Attacked (80 runs) | `M3_hybrid` | 62,880 (5,950.6) | **97.66%** (`[97.54, 97.77]` / `[97.24, 98.03]`) | 66.5% / **75** | 0.0% / 0 |

*Honest availability trade-off:* Single-point urban u-blox F9P multipath cannot meet a tight `3 m` alert limit reliably (`M3_hybrid` safely reports `0.0%` availability with `HPL ~ 10.6–12.9 m`, whereas `M2_araim` reports `70.1%` availability with `39,315` HMI events).

### 3. Mandatory Failure Modes (Tier 3)

![M06 Mandatory Failure Modes](assets/m06_failure_modes.svg)

| Failure Mode | `M0_l2` Full / Atk H-RMSE | `M1_robust` Full / Atk | `M2_araim` Full / Atk (HMI₁₅) | `M3_hybrid` Full / Atk (CovAtk / HMI₁₅) | Key Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `FM1` Coordinated slow pull-off (no LiDAR) | 23.37 / 11.53 m | 7.12 / 7.63 m | 16.66 / 9.20 m (219) | 5.92 / 6.63 m (88.8% / 0) | Common-mode ramp absorbed into receiver clock bias; GNSS-only FDE cannot observe it without a clock or LiDAR anchor. |
| `FM2` Persistent fault (`140 s > 10 s` lag) | 23.53 / 13.40 m | 7.88 / 11.09 m | 17.01 / 12.81 m (244) | 7.55 / 12.73 m (67.4% / 12) | Long-duration single-sat ramp drives attack-window drift and `12` urban HMI epochs (vs `244` in `M2_araim`). |
| `FM3` Satellite starvation (`3` sats, `80 s`) | 34.97 / 82.29 m | 10.08 / 23.45 m | 22.98 / 50.55 m (205) | 13.68 / 32.22 m (100.0% / 25) | Snapshot FDE loses redundancy (`min_pr=3`); ARAIM switches cleanly to the unavailable `pl_max=200 m` sentinel. |

### 4. Detection ROC & Uncertainty Calibration

![M06 ROC and Calibration](assets/m06_roc_calibration.svg)

- **Clean trajectory Gaussian NLL:** `M3_hybrid` improves horizontal NLL **187×** (`1,943.00 -> 10.38`) and vertical NLL **502×** (`2,562.54 -> 5.10`) relative to nominal `M2_araim`, while lowering `ECE_H` (`0.774 -> 0.501`) and `ECE_V` (`0.713 -> 0.354`).
- **Honest ROC finding:** On pooled Tier 2 runs (`14,870` attacked vs `47,210` clean epochs), normalized post-fit residual statistics yield `AUC = 0.470` (`max_ss_ratio`) / `0.403` (`chi2_stat`) for `M3_hybrid` versus `0.595` / `0.566` for `M2_araim`. Because `M3_hybrid` dynamically inflates per-satellite $\hat{\sigma}_i$ on jammed/corrupted measurements, normalized residuals shrink even while position accuracy and PL bounding improve dramatically — indicating that standalone attack classification should fuse $\hat{\sigma}_i$/`HPL` inflation with `SS` ratios rather than relying on `chi2` alone.

### 5. Local 500-Seed Tail-Bound Sweep (`M06.2` · `1,002` Jobs / `786,000` Epochs)

![M06.2 500-Seed Tail Bounds](assets/m06_tail_bounds_500seed.svg)

Executed locally across `18` `taskset -c` pinned CPU cores in `50.1 min` (`failed=0`, `I3=0`, `I4=0`, `I5=0`, `NaN=0`, both `I8` repeat probes bit-identical on `.jsonl`/`.tum` SHA-256 — `broadband_jam s00` matches `M06.1` byte-for-byte: `e0c4fa6180a6...`).

| Scenario (`M3_hybrid`, `n=500`) | `n_ep` (IPS `n_eff`) | H-RMSE `[95% CI]` (p95) | CovH (`n_eff` 95% CP) | Avail / HMI₁₅ | 95% Upper HMI Bound (raw / `n_eff`) | Delay `[95% CI]` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `broadband_jam` | 393,000 (118,651) | 6.451 `[6.414, 6.489]` (7.232 m) | 98.363% (`[98.289, 98.434]%`) | 64.62% / **0** | **`7.62e-6` / `2.52e-5`** | 40.26 `[37.44, 43.09]` s |
| `gradual_pulloff` (val-jittered) | 393,000 (28,911) | 6.886 `[6.855, 6.917]` (7.474 m) | 94.259% (`[93.984, 94.524]%`) | 76.94% / 1,908 | `5.04e-3` / `5.58e-3` | 15.80 `[13.75, 17.85]` s |
| **Pooled (`1,000` runs)** | **786,000 (65,449)** | — | **96.311%** (`[96.163, 96.454]%`) | 70.78% / 1,908 | `2.52e-3` (raw) | — |

*Honest ROC & availability note:* `0.00%` tight `AL_H=3 m` availability across all 1,000 runs; pooled residual ROC (`150,550` atk vs `625,450` clean) confirms `max_ss_ratio AUC = 0.4994`, `chi2_stat AUC = 0.4481` under dynamic σ-inflation.

### 6. `M03.3` `FM1 + Gated LiDAR` Ablation (Simulated LiDAR Deltas over Real GNSS/IMU)

No raw Velodyne `.bag` is stored on disk; relative `SE(3)` `LIDAR` rows are GT-derived with deterministic noise (`σ_t=0.12 m`, `σ_r=0.015 rad`) and a `[200, 260] s` corridor-degeneracy fault (`λ_min=5.0`, `+8 m/s` drift bias) overlaid on real `UrbanNav-HK Medium-Urban-1` `fm_coordinated_slow_pulloff` (`M3_hybrid`).

| Mode | H-RMSE | H-med | V-RMSE | HPL med | CovH | Avail @ 15 m | HMI₁₅ | `used / degen` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `lidar=0` (GNSS/IMU only) | 5.92 m | 4.16 m | 12.93 m | 10.58 m | 96.7% | 78.4% | 0 | 0 / 0 |
| `lidar=1` healthy | **5.01 m** | **3.60 m** | 9.35 m | 6.69 m | 90.2% | **95.8%** | **0** | 785 / 0 |
| `lidar=1` degen **gated** (`λ_min<50`) | **5.17 m** | **3.61 m** | **8.54 m** | 6.76 m | 88.7% | **91.7%** | **0** | 724 / 61 |
| `lidar=1` degen **ungated** (`thresh=0`) | 182.72 m | 7.25 m | 35.17 m | 10.22 m | 50.3% | 74.0% | 139 | 785 / 0 |

### 7. Reproducing M06 Locally

```bash
uv run --no-sync python scripts/run_m06_benchmark.py --config configs/m06_benchmark.yaml --stage prepare
docker run --rm -v "$PWD:/ws" -w /ws fgo_integrity:dev \
  /usr/bin/python3 scripts/run_m06_benchmark.py --config configs/m06_benchmark.yaml --stage execute --workers 18
uv run --no-sync python scripts/run_m06_benchmark.py --config configs/m06_benchmark.yaml --stage evaluate --cleanup-traces
MPLCONFIGDIR=/tmp/matplotlib uv run --no-sync python scripts/plot_m06_results.py \
  --bench-dir runs/m06_bench --out-dir docs/assets --hybrid-config configs/m05_hybrid.yaml \
  --gt-tum data/mcap/urbannav_hk_medium/gt_enu.tum
```

---

## Part II — Synthetic Verification Results (`M00`)

!!! note "Honest Scope"
    All plots below come from the pure-Python analytical simulation in `src/fgo_integrity/synthetic_sim.py`. They verify the **mathematics and software invariants** (`I2`, `I3`, `I4`, `I5`, `I8`) ahead of real UrbanNav-HK and FGI Jammertest 2025 evaluations (`M01–M06`).

## 1. Gradual Velocity-Matched Spoofing Pull-Off (Seed 42)

![3-panel synthetic gradual spoofing verification](assets/synthetic_spoof_demo.svg)

- **Scenario:** 80-epoch 3D urban loop (1 Hz, 9 MEO satellites, clock bias/drift, odometry priors, multipath burst on clean segment). A gradual velocity-matched ramp (`1.6 m/s`) is injected on mid-elevation satellite #2 over `t in [28, 60] s`.
- **Observed behavior:**
  - `M0_l2` (no FDE) follows the spoofed range and drifts substantially off trajectory.
  - `M2_araim` (pure L2 Gaussian + Woodbury SS-FDE) detects the separation, excludes the faulty satellite, and maintains tight radial `HPL` bounding.
  - `M3_hybrid` (monotone-clamped uncertainty & fault-prior aid + `s = 1.05`) demonstrates the exact interface contract (`PL_M3 >= PL_floor`).

## 2. Multi-Seed Synthetic Stanford Integrity Preview

![2-panel synthetic Stanford diagram preview](assets/stanford_synthetic_preview.svg)

25 independent synthetic seeds (2,000 total epochs) illustrating the Stanford zone layout (`Nominal`, `Unavailable`, `MI`, `HMI`) that `M06` will populate using real UrbanNav-HK & Jammertest-calibrated runs.

## 3. Reproducing Locally

```bash
uv run python -m fgo_integrity.cli smoke --seed 42
uv run python scripts/generate_portfolio_assets.py
```
