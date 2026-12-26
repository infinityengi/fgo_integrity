# Milestone Status Board (`docs/roadmap/STATUS.md`)

The **single** milestone board for `fgo_integrity`. Follow [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md) for task ordering, anti-stall rules, and escape hatches.

**States:** `todo` → `in-progress` → `mvp-done` (minimum viable gate met; optional stretch items may remain open) → `verified` (full real-dataset evidence recorded).

| ID | Milestone | Core Focus | MVP Gate | Stretch Goal | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M00** | [Scaffold & Synthetic Engine](M00-scaffold-and-toy.md) | Repo, spec, Python ARAIM/Woodbury engine, tests, visuals, Pages | Woodbury `< 1e-9`, clamp `I3/I5`, synthetic spoof smoke, CI + Pages live | Interactive Rerun preview | `mvp-done` | Populated on 2026-12-26; see verification output in session. |
| **M01** | [Wave-1 Data & SPP](M01-data-and-spp.md) | `.mcap` conversion (`GVINS sports_field`, `UrbanNav Medium-Urban-1`) & SPP | Open-sky SPP `< 3 m`, heading check `< 2°` | Multi-constellation BeiDou + Tokyo | `todo` | Links cataloged in `data/README.md` (no downloads yet). |
| **M02** | [GTSAM TC Baseline (`M0_l2`)](M02-gtsam-tc-baseline.md) | C++20 `fgo_integrity_core`, Pose3/Doppler/IMU factors, headless runner | `gtest` Jacobians `< 1e-6`, HK-Medium ATE `< 5 m` | Real-time ROS 2 Jazzy node replay | `todo` | Escape hatch: `BatchFixedLagSmoother` first. |
| **M03** | [Injector & Optional LiDAR](M03-injector-and-lidar.md) | Jammertest-2025 calibrated observable attacks + optional `KISS-ICP` | Zero-attack identity + 5 attack yamls | Degeneracy-gated LiDAR ablation | `todo` | Escape hatch: `lidar.enabled: false`. |
| **M04** | [FDE & Woodbury ARAIM (`M1`/`M2`)](M04-fde-and-araim-pl.md) | `M1_robust` + `M2_araim` C++ Woodbury monitor, FDE, bias freeze | `gtest` Woodbury `< 1e-9`, real-bag spoof detection | Dual-sat fault pairs + persistent block downdate | `todo` | Single-sat + constellation modes first. |
| **M05** | [Grey-Box ONNX & Conformal (`M3`)](M05-hybrid-onnx-and-conformal.md) | Clamped uncertainty/prior model (`ONNX Runtime`) + split conformal | `uncert_ublox_mit.onnx` parity `< 1e-5` & `I3` clamp | `PyPose` diff-GN + GSDC pretrain | `todo` | Escape hatch: LightGBM/MLP tabular first. |
| **M06** | [Benchmarks & Optional CLAIX](M06-headless-bench-and-claix.md) | Headless ablation matrix (`M0`–`M3`), failure modes, CIs | 20-seed local ablation table + failure plots | 500-seed CLAIX Slurm array | `todo` | Honest CIs & autocorrelation `n_eff`. |
| **M07** | [Visuals, Report & Release](M07-visuals-report-and-release.md) | Rerun `.rrd`, 6-page IEEE report, 10 slides, 75 s video, v1.0 | Publication figures, README GIF, report PDF | GitHub Pages embedded `.rrd` viewer | `todo` | Portfolio showcase polish. |
