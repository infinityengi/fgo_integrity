# `fgo_integrity`

![Animated real UrbanNav-HK Medium-Urban-1 gradual pull-off replay showing ENU trajectories, M3_hybrid HPL circle, error-vs-HPL timeline, and live polar GNSS skyplot](assets/urbannav_replay_demo.gif)

*Real `UrbanNav-HK Medium-Urban-1` (Tsim Sha Tsui) GNSS/IMU replay under `gradual_pulloff` (`seed 42`). Harsh-Urban-1 (Mong Kok) remains held out in `test` (`I6`).*

**Integrity-aware GNSS/IMU/LiDAR factor-graph localization.** Built by Om Prakash Sahu (RWTH Aachen University) as an independent, clean-room Apache-2.0 engineering project combining:

- **Discrete-time fixed-lag factor-graph smoothing** (GTSAM 4.3.0, ROS 2 Jazzy, C++20)
- **Analytical Woodbury Solution-Separation ARAIM Protection Levels** over joint `(Pose3, Clock)` posterior marginals (`I2 < 1e-9`, `I4`)
- **Monotone-clamped Student-t ONNX uncertainty & fault-prior aids** with frozen split-conformal scaling (`s_h = 1.325901, s_v = 1.774577 >= 1.0`, `I3`, `I5`)

## Real-Data Benchmark Highlights (`M06` / `M07`)

![Real UrbanNav-HK gradual pull-off error vs HPL timeline and Tier 2 20-seed delay and median HPL](assets/m07_error_hpl_delay.svg)

- **Clean (`zero_attack`):** `M3_hybrid` **`5.92 m` H-RMSE** (`96.69%` H / `97.5%` V cov, `0` HMI @ `AL_H = 15 m`, **`187×` lower `NLL_H`**) vs `M1_robust` `7.11 m`, `M2_araim` `16.59 m` (`4.20%` cov, `219` HMI), `M0_l2` `23.37 m`.
- **Pooled 20-seed attacked (`62,880` epochs, IPS `n_eff = 5,951`):** `M3_hybrid` **`97.66%` H-coverage** (`[97.24, 98.03]%`, **`75` HMI**) vs `M2_araim` `5.13%` (`19,923` HMI).
- **Hard invariants:** `I3=0, I4=0, I5=0, NaN=0` across all `364` (`M06.1`) + `1,000` (`M06.2` 500-seed) evaluated runs; all `I8` repeatability probes match bit-for-bit on SHA-256.
- **500-seed local tail bounds (`M06.2`, `786,000` `M3_hybrid` epochs):** `broadband_jam` `98.36%` H-cov / **`0` HMI** (95% upper HMI bound **`7.62e-6` raw / `2.52e-5` IPS `n_eff`**); `gradual_pulloff` `94.26%` H-cov (`1,908` HMI).
- **Gated LiDAR (`M03.3`) & ROS 2 Jazzy node (`fgo_integrity_ros`):** `λ_min < 50` degeneracy gate rejects `61/61` corrupt epochs (`5.17 m`, `0` HMI vs `182.72 m` / `139` HMI ungated); `rclcpp_lifecycle` wrapper passes `colcon build` & `ctest`.

![M06.2 Local 500-Seed Tail Bounds](assets/m06_tail_bounds_500seed.svg)

![M08 Real-World OOD and Live FGI Jammertest 2025 Verification](assets/m08_ood_and_jt25_verified.svg)

- **Real-world OOD & live-RF verification (`D16`, `M03`/`M05`/`M06` `verified`):** Held-out Mong Kok (`min=1,610.18 m` geofence `I6`, zero retraining, `I8` bit-exact) cuts clean H-med `22.61 → 7.94 m` & `jt25_broadband_ramp` HMI₁₅ `1,063 → 298` (honest OOD shift: `71.5%` clean H-cov); live FGI Jammertest 2025 (`1.4.6`/`3.1.3`/`2.2.5`, `--use-imu 0`) yields **`0` HMI** (`0.0%` avail) for `M3_hybrid` while `M2_araim` crashes on `jam_146`; zero-shot `UrbanNav-TK Odaiba` achieves `8.78 m` H-RMSE / **`99.4%` H-cov** / **`0` HMI₁₅**.

## System Architecture

![fgo_integrity system architecture diagram](assets/architecture.svg)

![Sliding-window factor graph topology](assets/factor_graph.svg)

## Quick Links

- [Results (`M00` & `M06`)](results.md) — full 366-job real-data ablation tables, Stanford grid, failure modes, and synthetic reference
- [License Audit (`I6`/`I7`)](LICENSE_AUDIT.md) — Apache-2.0 clean-room verification & quarantined GPL boundary
- [Getting Started](GETTING_STARTED.md) — host Python setup, tests, and Docker/CLAIX usage
- [Technical Specification](design/spec.md) — corrected `Pose3` Jacobians, invariants `I1–I8`, ablation ladder
- [Design Decisions (`D1–D16`)](design/decisions.md) — recorded pivots and escape-hatch activations
- [Progressive Roadmap](roadmap/STATUS.md) — milestone status board (`M00–M07`)
- [Reference Papers](research/literature.md) — foundational classics to 2026 (`arXiv:2610.32259`, `arXiv:2605.06100`)
- [Dataset Registry](research/datasets.md) — 3-wave download plan and preprocessing rules

!!! warning "Scope & Honesty Notice"
    Civil observable-level defensive research only; **not** certified for safety-of-life navigation. `D11` (`jt25_*` empirical calibration) and `D12` (held-out Mong Kok `1,610.18 m` geofence `I6`) are closed in `D16`; remaining honest findings include OOD coverage drop in harsher unseen Mong Kok (`71.5%` clean vs `96.7%` TST), `0.0%` availability on live-RF JT25 attacks and tight `AL_H = 3 m`, `M2_araim` crash under 22→1 sat blackout (`jam_146`), and residual ROC `AUC` drop under σ-inflation (`0.470` vs `0.595`).
