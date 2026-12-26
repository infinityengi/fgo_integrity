# Technical Specification Summary (`docs/design/spec.md`)

> Canonical source: root [`SPEC.md`](https://github.com/infinityengi/fgo_integrity/blob/main/SPEC.md). This page summarizes the corrected architecture, equations, and hard invariants rendered for GitHub Pages.

## Key Corrections Over v1.0 Blueprint

All 7 implementation issues caught in the pre-build review (`deep_research/02_blueprint_review_errata_and_data_plan.md`) are locked into `SPEC.md`:

1. **GTSAM `Pose3` right-tangent Jacobian** (`[rot(3), trans(3)]` body-frame order) including the lever-arm cross product `-[l^b]_x`, plus the **Sagnac range-rate term** in Doppler.
2. **Clean ablation separation** — `M1_robust` (Barron/Cauchy IRLS) is evaluated separately from `M2_araim` and `M3_hybrid` (pure L2 Gaussian factors + hard exclusion) so Woodbury downdating remains mathematically exact and positive-definite.
3. **Joint `(Pose3, Clock)` covariance extraction** via `smoother.getISAM2().jointMarginalCovariance({X(k), C(k)})` (with `BatchFixedLagSmoother` / `gtsam::Marginals` fallback).
4. **Radial `HPL` and nominal bias projection** — `PHMI_E = PHMI_N = 0.5 * PHMI_H`, `HPL = sqrt(PL_E^2 + PL_N^2)`, `VPL = PL_U`, and projected nominal bias `b_{k,q} = sum |(S_pos^(k))_{q,i}| b_nom,i`.
5. **Non-double-counted IMU bias RW** — `gtsam::ImuFactor` + explicit `gtsam::BetweenFactor<ConstantBias>` (never `CombinedImuFactor` + `BetweenFactor`).
6. **Cholesky-damped prior-conditioned differentiable Gauss–Newton** preventing `NaN` gradients when urban visibility drops below 4 satellites.
7. **Anchor-satellite median GT clock estimation & receiver-normalized C/N0** separating `uncert_ublox_mit.onnx` (Apache-2.0 clean) from `uncert_multi_nc.onnx` (non-commercial research).

## Hard Invariants (`I1–I8`)

| ID | Invariant | Verified At |
| :--- | :--- | :--- |
| **`I1`** | Analytical vs numerical Jacobian error `< 1e-6` | M02 (`gtest`) |
| **`I2`** | Woodbury vs full linear re-solve error `< 1e-9` and `S_k` SPD | M00 (`pytest`) + M04 (`gtest`) |
| **`I3`** | Monotone ML clamp: `PL_M3 >= PL_floor` on 100% of inputs | M00 (`pytest`) + M05 (`gtest`) |
| **`I4`** | Radial HPL: `HPL = hypot(PL_E, PL_N) >= max(PL_E, PL_N)` | M00 (`pytest`) |
| **`I5`** | Conformal scale `s >= 1.0` | M00 (`pytest`) |
| **`I6`** | Zero geographic train/test leakage (`>= 500 m` geofence) | M01 / M05 |
| **`I7`** | Zero GPL or `gnssFGO` code in repo or linked binaries | M00–M07 |
| **`I8`** | Deterministic reproducibility from fixed seed | M00 (`pytest`) + M06 |

## Separated Ablation Ladder

| Variant | GTSAM Noise Models | Integrity Layer | Claim |
| :--- | :--- | :--- | :--- |
| `M0_l2` | Pure L2 Gaussian | None | Baseline positioning |
| `M1_robust` | Barron/Cauchy + epoch GNC | Heuristic outlier downweighting | Robustness comparison only |
| `M2_araim` | Pure L2 Gaussian + hard exclusion | χ² + Woodbury SS-FDE + ARAIM (`P_sat = 1e-5`) | Analytical Gaussian PL |
| `M3_hybrid` | Pure L2 Gaussian with clamped ONNX `σ̂²` | Woodbury SS-FDE + clamped `P̂_fault` + conformal `s >= 1` | Monotone-safe inflation aid |
