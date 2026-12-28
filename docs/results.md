# Evaluation Results (`M00` Synthetic & `M06` Real-Data)

## Part I — Real-Data Benchmark Results (`M06` · `UrbanNav-HK Medium-Urban-1`)

> **Scope & Honest Caveats (`D11`–`D16`):** Sections 1–5 below report the historical **366-job headless C++20/GTSAM 4.3.0 sweep** (`364` evaluated runs + `2` `I8` repeatability probes) and **1,002-job 500-seed sweep** on real `UrbanNav-HK Medium-Urban-1` (`786` epochs, u-blox F9P + Xsens IMU, NovAtel SPAN-CPT GT). Key disclosures:
> 1. In Sections 1–5, `val [145, 360] s` is an **intra-route temporal holdout** (`>= 15 s` guards), and historical `jt25_*` runs used `parametric_escape_hatch` (`D11`). Both caveats are now **closed with real-world data in Section 8 (`D16`)**: held-out Mong Kok (`Harsh-Urban-1`, `min=1,610.18 m` geofence `I6`), empirical FGI Jammertest 2025 calibration + live-RF replays, and cross-city zero-shot `UrbanNav-TK Odaiba`.
> 2. Summaries are emitted as CSV + JSON in pure NumPy/SciPy (`pyarrow` is not installed in host `.venv`; Parquet is written conditionally when present, `D13`).
> 3. **All hard invariants passed** across all `364` `M06.1` runs, `1,000` `M06.2` runs, `20` Mong Kok runs, and `4` Tokyo runs (`I3=0`, `I4=0`, `I5=0`, `NaN=0`), with every `I8` repeatability probe matching bit-for-bit on `.jsonl` and `.tum` SHA-256.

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
- **Honest ROC finding:** On pooled Tier 2 runs (`14,870` attacked vs `47,210` clean epochs), normalized post-fit residual statistics yield `AUC = 0.470` (`max_ss_ratio`) / `0.402` (`chi2_stat`) for `M3_hybrid` versus `0.595` / `0.566` for `M2_araim`. Because `M3_hybrid` dynamically inflates per-satellite $\hat{\sigma}_i$ on jammed/corrupted measurements, normalized residuals shrink even while position accuracy and PL bounding improve dramatically — indicating that standalone attack classification should fuse $\hat{\sigma}_i$/`HPL` inflation with `SS` ratios rather than relying on `chi2` alone.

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

### 8. Real-World OOD Verification (`M08` / `D16` — Mong Kok, FGI JT25 & Tokyo Odaiba)

![M08 OOD and Real JT25 Verification](assets/m08_ood_and_jt25_verified.svg)

All runs below evaluate the **frozen** `uncert_ublox_mit.onnx` and **frozen** split-conformal scales (`s_h=1.325901, s_v=1.774577`) calibrated on Tsim Sha Tsui `cal [10, 130] s` with **zero retraining** (`I6`).

#### (a) Held-Out `UrbanNav-HK Harsh-Urban-1` (Mong Kok, `min=1,610.18 m` Geofence `I6`, `n=2,312` GT Epochs)

`I8` repeatability bit-identical on clean `M3_hybrid` (`.jsonl`: `113218b8f5bf...`, `.tum`: `3f983049825c...`); `20/20` runs `ok`, **`I3=0, I4=0, I5=0, NaN=0`**. Attack windows span `t_rel ∈ [650, 850] s` (`n_atk=201`).

| Scenario | `M0_l2` H-RMSE (med) | `M1_robust` H-RMSE (med) | `M2_araim` H-RMSE (CovH / HMI₁₅) | `M3_hybrid` H-RMSE (med / V-RMSE) | `M3` HPL med | `M3` CovH (`n_eff` 95% CP) | `M3` CovAtk / HMI₁₅ / HMI₃ |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `zero_attack` | 33.23 (22.61) m | 21.74 (10.91) m | 27.75 m (12.6% / 1,058) | **19.28** (7.94 / 50.99) m | 12.73 m | 71.5% (`[49.2, 88.1]`) | — / 305 / 0 |
| `broadband_jam` | 32.60 (22.09) m | 22.28 (13.42) m | 29.05 m (9.6% / 1,109) | **20.15** (9.64 / 52.81) m | 13.79 m | 74.1% | **100.0%** / 298 / 0 |
| `gradual_pulloff`* | 35.90 (23.09) m | 21.68 (10.51) m | 28.74 m (8.9% / 1,130) | 69.88 (8.19 / 129.95) m | 12.52 m | 68.4% (`[45.4, 86.2]`) | 65.2% / 334 / 0 |
| `jt25_broadband_ramp` | 35.62 (23.50) m | 26.91 (13.33) m | 30.93 m (13.6% / 1,063) | **27.28** (10.79 / 59.25) m | 13.80 m | 73.8% (`[51.8, 89.5]`) | **92.0%** / **298** / 0 |
| `jt25_meaconing_pulloff` | 40.79 (23.43) m | 21.96 (11.07) m | 40.60 m (9.4% / 1,118) | **36.50** (8.00 / 69.15) m | 13.69 m | 76.3% (`[56.9, 89.9]`) | 56.7% / **196** / 0 |

*`*` Honest OOD findings: (1) Under harsher unseen urban canyon severity, frozen TST conformal scales drop clean H-coverage from `96.7%` to `71.5%` (`NLL_H`: `3,460.41 → 42.35`), confirming exchangeability breaks across canyon severity; (2) `gradual_pulloff` `M3` H-RMSE (`69.88 m` vs `8.19 m` med) reflects a post-attack geometry bottleneck at `t_rel=887 s` (`num_pr=5`, `excl=4` leaving 1 sat → `597.2 m` spike); (3) `jt25_*` profiles are now empirically calibrated (`empirical_fgi_jammertest_2025`, closing `D11`).*

#### (b) Real FGI Jammertest 2025 Live-RF Static Replays (`--use-imu 0`, Fairdata `095782a8`)

| Session (Empirical RF Stats) | `M0_l2` H-RMSE | `M1_robust` H-RMSE | `M2_araim` H-RMSE (CovH / HMI₁₅) | `M3_hybrid` H-RMSE (H-med) | `M3` HPL med | `M3` CovH / Avail₁₅ / HMI₁₅ |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `jam_146` (50 W PRN, `C/N0 40→20`, `sats 22→1`) | 18,572.72 m | 63.55 m | **CRASH** (`IndeterminateSystem`) | 226.96 m (62.66 m) | 221.98 m | 89.2% / 0.0% / **0** |
| `meac_313` (10 W meac, `pr_res 10.7→1,813 m`) | 10,334.84 m | 1,352.72 m | 12,578.42 m (1.7% / 445) | 1,448.70 m (988.06 m) | 217.42 m | 41.5% / 0.0% / **0** |
| `spoof_225` (pos spoof, `C/N0 40→50`, `pr_res→358 m`) | 450.63 m | 83.00 m | 460.34 m (1.0% / 1,088) | 288.27 m (219.03 m) | 231.50 m | 49.3% / 0.0% / **0** |

*Honest live-RF note:* Without an IMU, sustained high-power jamming and coherent meaconing drive large static drift; `M3_hybrid` safely reports `0.0%` availability (`0` HMI across all 3 live-RF attacks) whereas `M2_araim` crashed on `jam_146` and emitted `1,533` combined HMI on `meac_313` + `spoof_225`.

#### (c) Cross-City Zero-Shot `UrbanNav-TK Odaiba` (`--use-imu 0`, `n=1,242` Epochs)

| `M0_l2` H-RMSE (med) | `M1_robust` H-RMSE (med) | `M2_araim` H-RMSE (CovH / Av15 / HMI₁₅) | `M3_hybrid` H-RMSE (med) | `M3` HPL med | `M3` CovH (`n_eff` 95% CP) / Av15 / HMI₁₅ |
| ---: | ---: | :---: | ---: | ---: | :---: |
| 21.40 (6.42) m | 7.89 (2.11) m | 13.86 m (91.9% / 46.9% / 48) | **8.78** (2.99) m | 22.72 m | **99.4%** (`[97.4, 99.9]`) / 16.6% / **0** |

*GNSS-only (`--use-imu 0`) because Tokyo IMU extrinsics are undocumented; `M3_hybrid` lowers clean `NLL_H` `32.73 → 5.85` and `ECE_H` `0.120 → 0.038`.*

### 9. Multi-Canyon OOD & Real Velodyne HDL-32E LiDAR (`M09` / `D17`)

![M09 Whampoa, Shinjuku, and Real Velodyne HDL-32E Verification](assets/m09_whampoa_shinjuku_lidar.svg)

All runs below reuse the **frozen** `uncert_ublox_mit.onnx` and **frozen** split-conformal scales (`s_h=1.325901, s_v=1.774577`, zero retraining, `I6`). All `20/20` `M09` runs pass `I3=0, I4=0, I5=0, NaN=0`.

#### (a) Held-Out `UrbanNav-HK Deep-Urban-1` (Whampoa, `min=704.04 m` Geofence `I6`, `n=1,535` Epochs)

`I8` repeatability bit-identical on clean `M3_hybrid` (`.jsonl`: `6d9b423c01db...`, `.tum`: `2eb401139643...`). `jt25_broadband_ramp` window: `t_rel ∈ [300, 500] s`.

| Scenario | `M0_l2` H-RMSE (med) | `M1_robust` H-RMSE (med) | `M2_araim` H-RMSE (CovH / HMI₁₅) | `M3_hybrid` H-RMSE (med / V-RMSE) | `M3` HPL med | `M3` CovH (`n_eff` 95% CP) | `M3` CovAtk / Av15 / HMI₁₅ |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `zero_attack` | 15.17 (9.35) m | **5.00** (3.17) m | 21.97 m (15.8% / 482) | 7.90 (4.03 / 22.06) m | 11.84 m | 91.4% (`[80.4, 97.3]`) | — / 75.2% / **49** |
| `jt25_broadband_ramp` | 87.86 (10.73) m | 49.93 (3.91) m | 96.36 m (22.2% / 336) | **35.05** (4.72 / 40.37) m | 13.02 m | 90.4% (`[73.7, 98.1]`) | **95.0%** / 58.8% / **6** |

*Clean `NLL_H`: `876.04 → 14.49` (`60.5×` lower); `jt25_broadband_ramp` `NLL_H`: `1,160.35 → 14.96` (`77.5×` lower) and HMI₁₅ cut **56×** (`336 → 6`).*

#### (b) Cross-City Zero-Shot `UrbanNav-TK Shinjuku` (`--use-imu 0`, `n=2,096` Epochs)

| `M0_l2` H-RMSE (med) | `M1_robust` H-RMSE (med) | `M2_araim` H-RMSE (CovH / Av15 / HMI₁₅) | `M3_hybrid` H-RMSE (med) | `M3` HPL med | `M3` CovH (`n_eff` 95% CP) / Av15 / HMI₁₅ |
| ---: | ---: | :---: | ---: | ---: | :---: |
| 36.11 (17.18) m | 13.81 (3.39) m | 24.37 m (76.8% / 35.4% / 160) | **12.71** (3.28) m | 39.24 m | **97.9%** (`[90.0, 99.9]`) / 0.05% / **0** |

*`M3_hybrid` lowers clean `NLL_H` `64.23 → 7.51` and `ECE_H` `0.295 → 0.104` with zero retraining.*

#### (c) Real Velodyne HDL-32E 10 Hz Chained ICP + Hessian `λ_min` Ablation (`UrbanNav-HK-Data20190428`, `n=468` GPS-Only Epochs, `12` Clock Resets)

Clean-room point-to-plane ICP (`scripts/extract_velodyne_icp_deltas.py`) chained `467/467` consecutive 10 Hz scans from the uncompressed `41 GB` bag (`r=0.997` forward / `0.261 m` med trans err / `0.13°` med yaw err vs NovAtel SPAN-CPT GT; natural `λ_min ∈ [51.3, 404.1]`, median `208.7`; `Data20190428/extrinsic.yaml` stores `LiDAR_T_body`, so inverse `R_b_l = R_z(-90°)` was verified empirically).

| Mode | H-RMSE | H-med | V-RMSE | HPL med | CovH | Avail @ 15 m | HMI₁₅ | `NLL_H` | `used / degen` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `lidar=0` (`M0_l2`) | 20.57 m | 14.92 m | 67.36 m | — | — | — | — | — | 0 / 0 |
| `lidar=0` (`M1_robust`) | 13.70 m | 7.40 m | 31.24 m | — | — | — | — | — | 0 / 0 |
| `lidar=0` (`M2_araim`) | 40.91 m | 14.67 m | 58.12 m | 5.83 m | 28.6% | 92.7% | 202 | 900.36 | 0 / 0 |
| `lidar=0` (`M3_hybrid`) | 32.83 m | 13.59 m | 83.92 m | 44.09 m | **86.8%** | 6.0% | **0** | 13.93 | 0 / 0 |
| **`lidar=1` real Velodyne (`λ_min≥50`)** | **10.65 m** | **5.61 m** | **18.14 m** | **16.23 m** | **86.8%** | **42.1%** | 8 | 15.64 | 467 / 0 |
| **`lidar=1` real + degen gated (`λ_min<50`)** | **11.09 m** | 7.50 m | 18.30 m | 16.74 m | **86.8%** | 38.7% | 8 | 16.13 | 413 / 54 |
| `lidar=1` real + degen **ungated** (`thresh=0`) | 52.34 m | 10.15 m | 18.16 m | 16.75 m | 69.9% | 38.5% | 8 | 219.90 | 467 / 0 |

*Honest note:* Real Velodyne ICP cuts `M3_hybrid` H-RMSE **3.1×** (`32.83 → 10.65 m`), V-RMSE **4.6×** (`83.92 → 18.14 m`), and lifts `Av15` **7×** (`6.0% → 42.1%`), while introducing `8` HMI₁₅ because frozen TST conformal `s_h` was not re-calibrated for LiDAR. On the injected `[150, 210] s` corridor slip (`λ_min=5.0, +8 m/s` `+Y`), the gate rejects `54/54` corrupt scans (`11.09 m` vs `52.34 m` ungated, `13.6×` better `NLL_H`).

#### (d) Offline GT-Replay Online ACI Drift Diagnostic (`D19` — Strictly Offline, Never Deployed Online)

![Offline GT-Replay ACI Drift Diagnostic](assets/m09_aci_drift_diagnostic.svg)

Per `SPEC.md` §5 and `D5`, Adaptive Conformal Inference (Gibbs & Candès 2021; `src/fgo_integrity/aci.py`, `scripts/run_aci_diagnostic.py`, `alpha=0.05`, `gamma=0.05`, causal `120 s` window, hard `I5` clamp `s_t >= 1.0`, `max_scale=10.0`) requires realized ground-truth errors at each epoch and is run **strictly as an offline drift diagnostic** — deployed `M3_hybrid` always uses frozen split-conformal scales (`s_h=1.325901, s_v=1.774577`). Both held-out routes pass with **`0` `I5` violations** and bit-exact determinism (`I8=True`).

| Held-Out Route (`I6`) | Axis | Frozen Cov (`s_off` / med PL) | Offline ACI Cov (`med_s` / `p95_s` / med PL) | `I5` Viol |
| :--- | :---: | :---: | :---: | ---: |
| Mong Kok (`Harsh-Urban-1`, `n=2,312`) | H | 71.54% (`1.326` / `12.73 m`) | **94.77%** (`1.440` / `6.012` / `19.56 m`) | 0 |
| Mong Kok (`Harsh-Urban-1`, `n=2,312`) | V | 63.32% (`1.775` / `30.47 m`) | **93.86%** (`2.961` / `10.000` / `49.42 m`) | 0 |
| Whampoa (`Deep-Urban-1`, `n=1,535`) | H | 91.40% (`1.326` / `11.84 m`) | **94.92%** (`1.070` / `4.254` / `9.93 m`) | 0 |
| Whampoa (`Deep-Urban-1`, `n=1,535`) | V | 53.75% (`1.775` / `19.30 m`) | **93.88%** (`2.610` / `10.000` / `24.71 m`) | 0 |

*Diagnostic takeaway:* Offline ACI quantifies how much scale inflation (`p95_s = 4.25–6.01` H, `10.00` V cap) would be required to recover ~94–95% empirical coverage under unseen urban canyon severity, confirming that the frozen TST scale drop on Mong Kok (`71.54%` H) is driven by spatial exchangeability shift rather than an estimator failure.

#### (e) Real GVINS Streaming & Open-Sky SPP Verification (`M01` `verified`, `D18`/`D20`)

Clean-room `liblz4` chunk-indexed streaming (`src/fgo_integrity/gvins.py`, `scripts/gvins2mcap.py`, zero GPL `gnss_comm` code `I7`) converts both real GVINS bags with `ros2 bag info -s mcap` PASS in `fgo_integrity:dev`:
- **`sports_field.bag` (`22.0 GB` → `17.6 MiB`, `D20`, open-sky):** `2,574` GPS+Galileo epochs (`2,574/2,574` converged, `0` clock jumps), `47,035` IMU samples, `2,664/2,664` (`100%`) RTK-Fixed GT; standard `15°` SPP (`n=2,173` matched) achieves **`med_h=1.80 m`**, **`rmse_h=2.08 m`**, **`p95_h=2.45 m`**, `rmse_3d=3.12 m`, `max_h=9.18 m`, **`passed_3m_gate=true`** (`10°` check: `1.64 m` med / `1.94 m` RMSE, `passed_3m_gate=true`), promoting `M01.1` and `M01` to `verified`.
- **`complex_environment.bag` (`17G` → `22.6 MiB`, `D18`, mixed corridor):** `3,190` epochs (`0` clock jumps), `61,159` IMU samples, `2,567/3,237` (`79.3%`) RTK-Fixed GT; `15°` SPP (`n=2,256` matched) achieves **`med_h=2.81 m`**, `rmse_h=10.08 m`, `p95_h=15.54 m`, `max_h=274.82 m` (honest indoor/corridor tail).

---

## Part II — Synthetic Verification Results (`M00`)

!!! note "Honest Scope"
    All plots below come from the pure-Python analytical simulation in `src/fgo_integrity/synthetic_sim.py`. They verify the **mathematics and software invariants** (`I2`, `I3`, `I4`, `I5`, `I8`) prior to the real-data evaluations in Part I.

## 1. Gradual Velocity-Matched Spoofing Pull-Off (Seed 42)

![3-panel synthetic gradual spoofing verification](assets/synthetic_spoof_demo.svg)

- **Scenario:** 80-epoch 3D urban loop (1 Hz, 9 MEO satellites, clock bias/drift, odometry priors, multipath burst on clean segment). A gradual velocity-matched ramp (`1.6 m/s`) is injected on mid-elevation satellite #2 over `t in [28, 60] s`.
- **Observed behavior:**
  - `M0_l2` (no FDE) follows the spoofed range and drifts substantially off trajectory.
  - `M2_araim` (pure L2 Gaussian + Woodbury SS-FDE) detects the separation, excludes the faulty satellite, and maintains tight radial `HPL` bounding.
  - `M3_hybrid` (monotone-clamped uncertainty & fault-prior aid + `s = 1.05`) demonstrates the exact interface contract (`PL_M3 >= PL_floor`).

## 2. Multi-Seed Synthetic Stanford Integrity Preview

![2-panel synthetic Stanford diagram preview](assets/stanford_synthetic_preview.svg)

25 independent synthetic seeds (2,000 total epochs) illustrating the Stanford zone layout (`Nominal`, `Unavailable`, `MI`, `HMI`) populated with real-data runs in Part I.

## 3. Reproducing Locally

```bash
uv run python -m fgo_integrity.cli smoke --seed 42
uv run python scripts/generate_portfolio_assets.py
```
