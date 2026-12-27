# M03 — Jammertest-Calibrated Interference Injector & Optional LiDAR

- **Status:** `verified` (`M03.1` empirically calibrated from real FGI Jammertest 2025 RINEX/JSON logs, closing `D11` per `D16`; `M03.2` verified; `M03.3` optional gated LiDAR `SE(3)` factor verified with `gtest` + `FM1` ablation; default remains `lidar.enabled: false` for bit-identical `I8` baselines)
- **Depends on:** M02 (does not block M04).
- **Goal:** Build the observable-level jamming/spoofing injector calibrated from FGI Jammertest 2025 RINEX/SBF logs and optionally integrate loose `KISS-ICP` `SE(3)` relative-pose factors with a Hessian degeneracy gate.

## MVP Exit Gate
- [x] Zero-attack injector run is bit-identical to clean observations (`I8`). *(Verified on real `UrbanNav Medium-Urban-1` `m02_trace.csv`: `sha256: 7eda69c3b5a596a2f6fcff7c793b4a404eacf4facb6887b5ce9982b6f6388794`, `cmp -s` PASS, `obs_modified=0`.)*
- [x] 5 parameterized YAML scenarios (broadband jam, swept jam, instant jump, velocity-matched pull-off, clock push) verified on `M0_l2` (plus `M1_robust` / `M2_araim` end-to-end integration on `gradual_pulloff` & `instant_jump`).
- [x] Real Jammertest 2025 $\Delta C/N_0(t)$ & loss-of-lock profile extracted from raw RINEX/JSON into `configs/interference/jt25_*.yaml`. *(Closed `D11` per `D16` via `scripts/calibrate_jt25_real.py` on Fairdata Etsin `095782a8-4e31-456e-8719-7021b4c96362`, noting `.json` CEST UTC+2 `-7200 s` offset: `jam_146` `C/N0 40→20 dB-Hz` / `sats 22→1`, `meac_313` `pr_res_p95 10.65→1,813.4 m`, `spoof_225` `C/N0 40→50 dB-Hz` / `pr_res_p95→358.4 m`. Both `jt25_*.yaml` now carry `calibration_source: empirical_fgi_jammertest_2025`.)*

## Verification Summary (Real `UrbanNav Medium-Urban-1` `m02_trace.csv`, 786 epochs / 7,567 OBS)

- **Host CI (`make verify-host`):** `ruff check`, `ruff format --check`, `mypy` strict, `pytest -q` **41/41 passed** (`tests/test_interference.py` covers `I8` SHA-256 identity, fixed-seed determinism, all 6 modes + both `jt25_*.yaml`, Doppler-consistent `gradual_pulloff`, and `extract_jt25_profile`).
- **Scenario perturbation check on real `m02_trace.csv`:**

| Config | Mode | Obs Modified | Obs Dropped | Target / Peak Perturbation |
| :--- | :--- | ---: | ---: | :--- |
| `zero_attack.yaml` | `zero_attack` | 0 | 0 | Byte-identical SHA-256 (`I8`) |
| `broadband_jam.yaml` | `broadband_jam` | 1,338 | 302 | Broadband $\Delta C/N_0$ + noise + dropouts |
| `swept_jam.yaml` | `swept_jam` | 1,801 | 262 | Swept $\Delta C/N_0(t)$ + burst dropouts |
| `instant_jump.yaml` | `instant_jump` | 151 | 0 | `(1, 26)`, `+35 m` step (`[150, 300] s`) |
| `gradual_pulloff.yaml` | `gradual_pulloff` | 201 | 0 | `(1, 26)`, `0.5 m/s -> 60 m` + Doppler (`[150, 350] s`) |
| `clock_push.yaml` | `clock_push` | 1,338 | 0 | Common-mode `+120 m` ramp |
| `jt25_broadband_ramp.yaml` | `broadband_jam` | 2,166 | 535 | `empirical_fgi_jammertest_2025` (`D16`, historical `M06.1` used `D11`) |
| `jt25_meaconing_pulloff.yaml` | `gradual_pulloff` | 241 | 0 | `(1, 26)`, `75 m`, `empirical_fgi_jammertest_2025` (`D16`) |

## Escape Hatch
- Keep `lidar.enabled: false` as a first-class supported mode so LiDAR pointcloud/extrinsics debugging never blocks integrity milestones (`M04`–`M06`).
- If SBF parsing slows down `jt25` calibration, use the RINEX files + published scenario logs directly (or parametric escape hatch `D11` until raw downloads complete).

## Stretch Goals (`M03.3` — Gated `SE(3)` LiDAR Relative-Pose Factor)
- [x] Hessian minimum-eigenvalue degeneracy gate (`λ_min < 50.0`) + `gtsam::BetweenFactor<Pose3>` implemented in `fgo_integrity_core` (`fusion_engine.{hpp,cpp}`, `m02_headless_runner.cpp --lidar-enabled`), `scripts/extract_kiss_icp_deltas.py` (inline `LIDAR` overlay + optional `kiss-icp` loader), `gtest` `test_lidar_degen` (3/3 PASSED, core 6/6 PASSED), and `pytest tests/test_lidar_degen.py`.
- [x] Evaluate on **real Velodyne HDL-32E scans** (`UrbanNav-HK-Data20190428`, `41 GB` uncompressed bag, `467/467` 10 Hz chained point-to-plane ICP deltas, `r=0.997` forward / `0.261 m` med err / `0.13°` yaw err vs GT, `λ_min ∈ [51.3, 404.1]` med `208.7`, `D17`). Note: natural outdoor scans stayed above `50.0`, so corridor-degeneracy gating was verified via an injected `[150, 210] s` slip (`λ_min=5.0`, `+8 m/s` forward `+Y`) overlaid on the real scans.

### Real Velodyne HDL-32E Ablation (`M3_hybrid`, `Data20190428`, `468` GPS-Only Epochs, `D17`)

| Mode | H-RMSE | H-med | V-RMSE | HPL med | CovH | Avail @ 15 m | HMI₁₅ | `used / degen` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `lidar=0` (GNSS/IMU only) | 32.83 m | 13.59 m | 83.92 m | 44.09 m | 86.8% | 6.0% | **0** | 0 / 0 |
| `lidar=1` real Velodyne (`λ_min≥50`) | **10.65 m** | **5.61 m** | **18.14 m** | **16.23 m** | 86.8% | **42.1%** | 8 | 467 / 0 |
| `lidar=1` real + degen **gated** (`λ_min<50`) | **11.09 m** | 7.50 m | 18.30 m | 16.74 m | 86.8% | 38.7% | 8 | 413 / 54 |
| `lidar=1` real + degen **ungated** (`thresh=0`) | 52.34 m | 10.15 m | 18.16 m | 16.75 m | 69.9% | 38.5% | 8 | 467 / 0 |

### `FM1 + Gated LiDAR` Ablation (`M3_hybrid`, Real GNSS/IMU + Simulated LiDAR Deltas)

| Mode | H-RMSE | H-med | V-RMSE | HPL med | CovH | Avail @ 15 m | HMI₁₅ | `used / degen` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `lidar=0` (GNSS/IMU only) | 5.92 m | 4.16 m | 12.93 m | 10.58 m | 96.7% | 78.4% | 0 | 0 / 0 |
| `lidar=1` healthy (`σ=0.12 m`) | **5.01 m** | **3.60 m** | 9.35 m | 6.69 m | 90.2% | **95.8%** | **0** | 785 / 0 |
| `lidar=1` degen **gated** (`λ_min<50`) | **5.17 m** | **3.61 m** | **8.54 m** | 6.76 m | 88.7% | **91.7%** | **0** | 724 / 61 |
| `lidar=1` degen **ungated** (`thresh=0`) | 182.72 m | 7.25 m | 35.17 m | 10.22 m | 50.3% | 74.0% | 139 | 785 / 0 |

*Honest note:* Adding `σ=0.12 m` relative LiDAR constraints without re-calibrating split-conformal `s_h` tightens `HPL med` (`10.58 -> 6.69 m`) and boosts availability (`78.4 -> 95.8%`) while slightly lowering raw `CovH` (`96.7 -> 88.7–90.2%`); re-calibration is needed whenever sensor configuration changes. All 4 runs passed `I3/I4/I5/NaN` invariants (`inv=True`).
