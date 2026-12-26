# Design Decisions & Pivots (`docs/design/decisions.md`)

Log every architectural decision, errata override, or escape-hatch activation here so the repo stays auditable and never stalls on rigid early assumptions.

| ID | Date | Decision | Rationale |
| :--- | :--- | :--- | :--- |
| **D1** | 2026-12-26 | Discrete fixed-lag smoothing (`IncrementalFixedLagSmoother` / `BatchFixedLagSmoother` escape hatch) rather than continuous-time GP factor graphs | Keeps a clean-room architectural distinction from RWTH IRT's `gnssFGO` and matches Hu et al. (2026, `arXiv:2610.32259`) Woodbury ARAIM derivation. |
| **D2** | 2026-12-26 | Separate `M1_robust` (IRLS/GNC) from `M2_araim`/`M3_hybrid` (pure L2 Gaussian + hard exclusion) | Prevents non-PSD Woodbury downdates (`S_k = R_k - H_k P_0 H_k^T`) caused by subtracting unweighted information from IRLS-weighted posteriors. |
| **D3** | 2026-12-26 | Use `gtsam::ImuFactor` + explicit `BetweenFactor<ConstantBias>` instead of `CombinedImuFactor` | Avoids double-counting bias random walk and enables clean bias-RW tightening/anchoring during `STATE_ALERT`. |
| **D4** | 2026-12-26 | Joint `(Pose3, Clock)` marginal covariance for Woodbury downdating + radial `HPL = hypot(PL_E, PL_N)` | Vertical position and receiver clock bias are strongly correlated; ignoring clock cross-covariance underbounds `VPL`/`HPL`. Euclidean norm prevents diagonal $\sqrt{2}$ underbounding. |
| **D5** | 2026-12-26 | Monotone-clamped ML + frozen offline split-conformal inflation ($s \ge 1$); ACI only in GT replay | Ensures ML can never shrink PL below physical elevation floor (`I3`, `I5`). Honest coverage claim (no aviation $10^{-7}$ certification claim). |
| **D6** | 2026-12-26 | Apache-2.0 license with strict GPL quarantine | Avoids contamination from `GVINS`, `gnss_comm`, `IC-GVINS`, `FAST-LIO2`, `GLIO`, and `evo` Python API. Foxglove 2.0 replaced with Rerun SDK (MIT/Apache-2.0) and Lichtblick (MPL-2.0). |
| **D7** | 2026-12-26 | Progressive milestone structure (`mvp-done` + documented escape hatches) | Early data/GTSAM/LiDAR bugs should trigger a clean fallback (e.g., `BatchFixedLagSmoother`, `lidar.enabled: false`, GPS+Galileo first) rather than stalling the project. |
| **D8** | 2026-12-26 | Dual ML checkpoints: `uncert_ublox_mit.onnx` vs `uncert_multi_nc.onnx` | Keeps Apache-2.0 redistributable weights cleanly separated from `CC-BY-NC-SA` datasets (GSDC, GVINS). |
