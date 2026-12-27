# M03 — Jammertest-Calibrated Interference Injector & Optional LiDAR

- **Status:** `mvp-done` (`M03.1` via parametric escape hatch `D11`, `M03.2` complete, `M03.3` optional gated LiDAR `SE(3)` factor verified with `gtest` + `FM1` ablation; default remains `lidar.enabled: false` for bit-identical `I8` baselines)
- **Depends on:** M02 (does not block M04).
- **Goal:** Build the observable-level jamming/spoofing injector calibrated from FGI Jammertest 2025 RINEX/SBF logs and optionally integrate loose `KISS-ICP` `SE(3)` relative-pose factors with a Hessian degeneracy gate.

## MVP Exit Gate
- [x] Zero-attack injector run is bit-identical to clean observations (`I8`). *(Verified on real `UrbanNav Medium-Urban-1` `m02_trace.csv`: `sha256: 7eda69c3b5a596a2f6fcff7c793b4a404eacf4facb6887b5ce9982b6f6388794`, `cmp -s` PASS, `obs_modified=0`.)*
- [x] 5 parameterized YAML scenarios (broadband jam, swept jam, instant jump, velocity-matched pull-off, clock push) verified on `M0_l2` (plus `M1_robust` / `M2_araim` end-to-end integration on `gradual_pulloff` & `instant_jump`).
- [ ] Real Jammertest 2025 $\Delta C/N_0(t)$ & loss-of-lock profile extracted from raw SBF/RINEX into `configs/interference/jt25_*.yaml`. *(Escape hatch `D11` active: `jt25_broadband_ramp.yaml` and `jt25_meaconing_pulloff.yaml` are shipped with explicit `calibration_source: parametric_escape_hatch` citing FGI Jammertest 2025, and `scripts/extract_jt25_profile.py` is implemented and unit-tested for raw SBF/RINEX ingestion once logs are downloaded.)*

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
| `jt25_broadband_ramp.yaml` | `broadband_jam` | 2,166 | 535 | `parametric_escape_hatch` (`D11`) |
| `jt25_meaconing_pulloff.yaml` | `gradual_pulloff` | 241 | 0 | `(1, 26)`, `75 m`, `parametric_escape_hatch` (`D11`) |

## Escape Hatch
- Keep `lidar.enabled: false` as a first-class supported mode so LiDAR pointcloud/extrinsics debugging never blocks integrity milestones (`M04`–`M06`).
- If SBF parsing slows down `jt25` calibration, use the RINEX files + published scenario logs directly (or parametric escape hatch `D11` until raw downloads complete).

## Stretch Goals (`M03.3` — Gated `SE(3)` LiDAR Relative-Pose Factor)
- [x] Hessian minimum-eigenvalue degeneracy gate (`λ_min < 50.0`) + `gtsam::BetweenFactor<Pose3>` implemented in `fgo_integrity_core` (`fusion_engine.{hpp,cpp}`, `m02_headless_runner.cpp --lidar-enabled`), `scripts/extract_kiss_icp_deltas.py` (inline `LIDAR` overlay + optional `kiss-icp` loader), `gtest` `test_lidar_degen` (3/3 PASSED, core 6/6 PASSED), and `pytest tests/test_lidar_degen.py`.
- [ ] Evaluate on real Velodyne/Ouster scans from `UrbanLoco-HK` featureless corridor (current ablation below uses GT-derived noisy/degenerate simulated LiDAR deltas overlaid on real `UrbanNav-HK Medium-Urban-1` GNSS/IMU, explicitly labeled).

### `FM1 + Gated LiDAR` Ablation (`M3_hybrid`, Real GNSS/IMU + Simulated LiDAR Deltas)

| Mode | H-RMSE | H-med | V-RMSE | HPL med | CovH | Avail @ 15 m | HMI₁₅ | `used / degen` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `lidar=0` (GNSS/IMU only) | 5.92 m | 4.16 m | 12.93 m | 10.58 m | 96.7% | 78.4% | 0 | 0 / 0 |
| `lidar=1` healthy (`σ=0.12 m`) | **5.01 m** | **3.60 m** | 9.35 m | 6.69 m | 90.2% | **95.8%** | **0** | 785 / 0 |
| `lidar=1` degen **gated** (`λ_min<50`) | **5.17 m** | **3.61 m** | **8.54 m** | 6.76 m | 88.7% | **91.7%** | **0** | 724 / 61 |
| `lidar=1` degen **ungated** (`thresh=0`) | 182.72 m | 7.25 m | 35.17 m | 10.22 m | 50.3% | 74.0% | 139 | 785 / 0 |

*Honest note:* Adding `σ=0.12 m` relative LiDAR constraints without re-calibrating split-conformal `s_h` tightens `HPL med` (`10.58 -> 6.69 m`) and boosts availability (`78.4 -> 95.8%`) while slightly lowering raw `CovH` (`96.7 -> 88.7–90.2%`); re-calibration is needed whenever sensor configuration changes. All 4 runs passed `I3/I4/I5/NaN` invariants (`inv=True`).
