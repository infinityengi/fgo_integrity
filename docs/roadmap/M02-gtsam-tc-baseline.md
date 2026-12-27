# M02 — C++20 GTSAM 4.3 Tightly Coupled GNSS+IMU Baseline (`M0_l2`)

- **Status:** `in-progress` (`M02.1` and `M02.2` `mvp-done`; `M02.3` end-to-end real run deterministic & verified, `< 5 m` H-ATE gate honestly missed on pure L2 `M0_l2` — logged as `D10`, advances to `M03`/`M04`)
- **Depends on:** M00, M01.
- **Goal:** Build `fgo_integrity_core` (decoupled from ROS 2 for fast `gtest` & HPC runs) with exact `Pose3` right-tangent pseudorange/Doppler factors and `ImuFactor` + explicit `BetweenFactor<ConstantBias>`.

## MVP Exit Gate
- [x] Docker image (Ubuntu 24.04 + ROS 2 Jazzy + GTSAM 4.3.0) builds cleanly. *(Verified: `fgo_integrity:dev`, `GTSAM_VERSION` `4.3.0`, `ctest` 2/2 passed.)*
- [x] `gtest` numerical vs analytical Jacobian error $< 10^{-6}$ (`I1`) including nonzero yaw and nonzero lever arm $l^b$. *(Verified inside `fgo_integrity:dev`: `test_factors` 11/11 PASSED incl. `FactorsI1Gtsam.*` with GTSAM 4.3.0 `numericalDerivative*` and `ImuTopologyGtsam.ImuFactorPlusExplicitBetweenFactor`; `test_woodbury_cpp` 3/3 PASSED verifying `I2 < 1e-9` and `I3`/`I5` clamps.)*
- [ ] Headless runner executes `M0_l2` on `UrbanNav Medium-Urban-1` with horizontal ATE $< 5\text{ m}$. *(End-to-end deterministic execution PASSED on real `m02_trace.csv` with zero GT state leakage: 786/786 poses, `15.8 s`, SHA-256 `3294c9ce4087...`, est 1 s step `5.16 m` vs GT `5.20 m`. Honest metric shortfall: `ate_h_rmse_m=23.37 m`, `ate_h_median_m=11.09 m`, `ate_h_p95_m=51.47 m`, `ate_h_max_m=65.85 m`, `ate_u_rmse_m=63.09 m`, `ate_3d_rmse_m=67.28 m`, `passed_h_gate=false` — expected for pure L2 Gaussian without iono/FDE/IRLS in HK urban canyon; see `D10`.)*

## Real `UrbanNav Medium-Urban-1` Pure-L2 Ablation (`scripts/eval_tum_ate.py`)

| Run | `rmse_h` | `med_h` | `p95_h` | `max_h` | `rmse_u` | `rmse_3d` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| M01 SPP (no IMU/Doppler) | 25.86 m | 11.85 m | 59.87 m | — | — | 67.20 m |
| `m02_no_imu` (`--use-imu 0`) | 25.87 m | 11.78 m | 60.75 m | 114.43 m | 61.29 m | 66.52 m |
| `m02_no_dop` (`--use-doppler 0`) | 26.50 m | 13.37 m | 60.30 m | 123.48 m | 67.39 m | 72.41 m |
| `m02_tight_imu` (`--accel-sigma 0.02 --gyro-sigma 0.002`) | 23.75 m | 11.54 m | 50.82 m | 66.06 m | 63.88 m | 68.16 m |
| **`m02_m0_l2` (default PR+Dop+IMU)** | **23.37 m** | **11.09 m** | **51.47 m** | **65.85 m** | **63.09 m** | **67.28 m** |

## Verification Evidence (2026-12-26)
- `docker run --rm fgo_integrity:dev`: `GTSAM_VERSION_MAJOR 4`, `MINOR 3`, `PATCH 0`; `ctest --test-dir /ws/build/fgo_integrity_core --output-on-failure` (`2/2` passed in `0.01 s`); `test_woodbury_cpp` (`3/3 PASSED`); `test_factors` (`11/11 PASSED`).
- Deterministic reproduction (`I8`): re-running `m02_headless_runner` inside `fgo_integrity:dev` on `m02_trace.csv` produced identical SHA-256 `3294c9ce4087bab4aeaee6056841f8b7aa90dbd4c0218556f8744aa835877576` (`elapsed_ms=15756`).
- Invariant audit: `test_factors.cpp` enforces `kJacTol = 1e-6` (`I1`); `test_woodbury_cpp.cpp` enforces `< 1e-9` (`I2`). Zero `CombinedImuFactor` instantiations (`ImuFactor` + explicit `BetweenFactor<ConstantBias>` only, Errata Fix #5 / `D3`).
- Clean-room audit (`I7`): zero GPL/`gnss_comm`/`gnssFGO`/`evo` API code in `src/`, `scripts/`, `tests/`, `ros2_ws/`, `docker/`. Tracked data audit (`I6`): zero raw/mcap/tum/model files tracked.

## Escape Hatch
If `IncrementalFixedLagSmoother` marginal caching misbehaves after clock resets or factor removals, run **`gtsam::BatchFixedLagSmoother`** over the 10 s window first—same interface, deterministic relinearization, optimize speed later.

## Stretch Goals
- [x] Live ROS 2 Jazzy composable lifecycle node replay (`fgo_integrity_ros`). *(Implemented `ros2_ws/src/fgo_integrity_ros/src/fgo_integrity_node.cpp` wrapping `BatchFixedLagFusionEngine` with `fgo_integrity_msgs` publishers and `configure -> activate -> deactivate -> cleanup` lifecycle transitions; `colcon build` + `ctest` `test_lifecycle_node` 1/1 PASSED in `0.43 s` inside `fgo_integrity:dev`.)*
