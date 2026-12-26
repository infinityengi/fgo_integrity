# `fgo_integrity`

![Animated synthetic smoke replay showing trajectory drift of M0_l2 vs integrity-aware M3_hybrid with color-coded HPL circle](assets/spoof_replay_demo.gif)

*M00 analytical synthetic verification replay — real UrbanNav & FGI Jammertest 2025 evaluations are scheduled in M01–M06.*

**Integrity-aware GNSS/IMU/LiDAR factor-graph localization.** Built by Om Prakash Sahu (RWTH Aachen University) as an independent, clean-room Apache-2.0 engineering project combining:

- **Discrete-time fixed-lag factor-graph smoothing** (GTSAM 4.3+, ROS 2 Jazzy, C++20)
- **Analytical Woodbury Solution-Separation ARAIM Protection Levels** over joint `(Pose3, Clock)` posterior marginals
- **Monotone-clamped ML uncertainty & fault-prior aids** (`ONNX Runtime`) with frozen split-conformal scaling (`s >= 1.0`)

## System Architecture

![fgo_integrity system architecture diagram](assets/architecture.svg)

![Sliding-window factor graph topology](assets/factor_graph.svg)

## Quick Links

- [Getting Started](GETTING_STARTED.md) — host Python setup, tests, and Docker/CLAIX roadmap
- [Synthetic Verification Results (`M00`)](results.md) — Woodbury exactness, radial HPL, and spoof replay preview
- [Technical Specification](design/spec.md) — corrected `Pose3` Jacobians, invariants `I1–I8`, ablation ladder
- [Progressive Roadmap](roadmap/STATUS.md) — MVP exit gates and escape hatches (`M00–M07`)
- [Reference Papers](research/literature.md) — foundational classics to 2026 (`arXiv:2610.32259`, `arXiv:2605.06100`)
- [Dataset Registry](research/datasets.md) — 3-wave download plan and preprocessing rules

!!! warning "Scope & Honesty Notice"
    Simulation and civil research only. This repository does **not** claim aviation or automotive safety certification, and `M00` figures are strictly analytical synthetic verification tests until `M01–M06` real-dataset benchmarks complete.
