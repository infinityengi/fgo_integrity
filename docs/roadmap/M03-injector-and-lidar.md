# M03 — Jammertest-Calibrated Interference Injector & Optional LiDAR

- **Status:** `todo`
- **Depends on:** M02 (does not block M04).
- **Goal:** Build the observable-level jamming/spoofing injector calibrated from FGI Jammertest 2025 RINEX/SBF logs and optionally integrate loose `KISS-ICP` `SE(3)` relative-pose factors with a Hessian degeneracy gate.

## MVP Exit Gate
- [ ] Zero-attack injector run is bit-identical to clean observations (`I8`).
- [ ] 5 parameterized YAML scenarios (broadband jam, swept jam, instant jump, velocity-matched pull-off, clock push) verified on `M0_l2`.
- [ ] Real Jammertest 2025 $\Delta C/N_0(t)$ & loss-of-lock profile extracted into `configs/interference/jt25_*.yaml`.

## Escape Hatch
- Keep `lidar.enabled: false` as a first-class supported mode so LiDAR pointcloud/extrinsics debugging never blocks integrity milestones (`M04`–`M06`).
- If SBF parsing slows down `jt25` calibration, use the RINEX files + published scenario logs directly.

## Stretch Goals
- [ ] `KISS-ICP` degeneracy-gated `SE(3)` factor tested on `UrbanLoco-HK` featureless corridor.
