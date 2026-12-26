# M02 — C++20 GTSAM 4.3 Tightly Coupled GNSS+IMU Baseline (`M0_l2`)

- **Status:** `todo`
- **Depends on:** M00, M01.
- **Goal:** Build `fgo_integrity_core` (decoupled from ROS 2 for fast `gtest` & HPC runs) with exact `Pose3` right-tangent pseudorange/Doppler factors and `ImuFactor` + explicit `BetweenFactor<ConstantBias>`.

## MVP Exit Gate
- [ ] Docker image (Ubuntu 24.04 + ROS 2 Jazzy + GTSAM 4.3.0) builds cleanly.
- [ ] `gtest` numerical vs analytical Jacobian error $< 10^{-6}$ (`I1`) including nonzero yaw and nonzero lever arm $l^b$.
- [ ] Headless `.mcap` runner executes `M0_l2` on `UrbanNav Medium-Urban-1` with horizontal ATE $< 5\text{ m}$.

## Escape Hatch
If `IncrementalFixedLagSmoother` marginal caching misbehaves after clock resets or factor removals, run **`gtsam::BatchFixedLagSmoother`** over the 10 s window first—same interface, deterministic relinearization, optimize speed later.

## Stretch Goals
- [ ] Live ROS 2 Jazzy composable lifecycle node replay (`fgo_integrity_ros`).
