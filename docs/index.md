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

![M09 Held-Out Whampoa, Tokyo Shinjuku, and Real Velodyne HDL-32E Verification](assets/m09_whampoa_shinjuku_lidar.svg)

- **Real-world OOD, live-RF & real Velodyne verification (`D16`/`D17`, `M03`/`M05`/`M06` `verified`):** 5 urban routes across 2 cities (TST, held-out Mong Kok `min=1,610.18 m`, held-out Whampoa `min=704.04 m` **`6` vs `336` `jt25` HMI₁₅**, Tokyo Odaiba `99.4%` / `0` HMI₁₅, Tokyo Shinjuku `97.9%` / `0` HMI₁₅), live FGI Jammertest 2025 (`0` HMI for `M3`, `M2` crashed on `jam_146`), and **real Velodyne HDL-32E 10 Hz chained ICP** (`Data20190428`, `467/467` scans, `r=0.997`, `32.83 → 10.65 m` H-RMSE, `54/54` degen rejected vs `52.34 m` ungated).
- **Real `GVINS` streaming (`M01` `verified`, `D18`/`D20`, `I7`):** clean-room `liblz4` indexed streaming converts `sports_field.bag` (`22.0 GB → 17.6 MiB`, `ros2 bag info -s mcap` PASS, `2,574` epochs, `47,035` IMU, `100%` RTK-Fixed, open-sky SPP **`med_h=1.80 m` / `rmse_h=2.08 m` PASS**) and `complex_environment.bag` (`17G → 22.6 MiB`, `med_h=2.81 m`).
- **Offline GT-replay Online ACI drift diagnostic (`M05` stretch, `D19`, strictly offline — never deployed online):** [ACI diagnostic figure](assets/m09_aci_drift_diagnostic.svg) tracks OOD scale drift with hard `I5` clamp (`s_t >= 1.0`, `0` violations), lifting held-out Mong Kok H-coverage `71.54% → 94.77%` (`med_s=1.440`) and Whampoa `91.40% → 94.92%` (`med_s=1.070`).

## System Architecture

![fgo_integrity system architecture diagram](assets/architecture.svg)

![Sliding-window factor graph topology](assets/factor_graph.svg)

## Quick Links

- [Results (`M00` & `M06`)](results.md) — full 366-job real-data ablation tables, Stanford grid, failure modes, and synthetic reference
- [License Audit (`I6`/`I7`)](LICENSE_AUDIT.md) — Apache-2.0 clean-room verification & quarantined GPL boundary
- [Getting Started](GETTING_STARTED.md) — host Python setup, tests, and Docker/CLAIX usage
- [Technical Specification](design/spec.md) — corrected `Pose3` Jacobians, invariants `I1–I8`, ablation ladder
- [Design Decisions (`D1–D20`)](design/decisions.md) — recorded pivots and escape-hatch activations
- [Progressive Roadmap](roadmap/STATUS.md) — milestone status board (`M00–M07`)
- [Reference Papers](research/literature.md) — foundational classics to 2026 (`arXiv:2610.32259`, `arXiv:2605.06100`)
- [Dataset Registry](research/datasets.md) — 3-wave download plan and preprocessing rules

!!! warning "Scope & Honesty Notice"
    Civil observable-level defensive research only; **not** certified for safety-of-life navigation. `D11` (`jt25_*` empirical calibration) and `D12` (held-out Mong Kok `1,610.18 m` geofence `I6`) are closed in `D16`; remaining honest findings include OOD coverage drop in harsher unseen Mong Kok (`71.5%` clean vs `96.7%` TST), `0.0%` availability on live-RF JT25 attacks and tight `AL_H = 3 m`, `M2_araim` crash under 22→1 sat blackout (`jam_146`), and residual ROC `AUC` drop under σ-inflation (`0.470` vs `0.595`).
