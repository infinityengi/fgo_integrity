# M04 — Classical Robustness (`M1`) & Woodbury ARAIM Integrity (`M2`)

- **Status:** `todo`
- **Depends on:** M02 (and M03 for full attack sweeps).
- **Goal:** Implement `M1_robust` (separate Barron/Cauchy IRLS baseline) and `M2_araim` (pure L2 Gaussian GTSAM factors + joint `(Pose3, Clock)` Woodbury Solution-Separation FDE + radial `HPL`/`VPL` + IMU bias freeze during `STATE_ALERT`).

## MVP Exit Gate
- [ ] `gtest` verifies C++ Woodbury downdate against full linear re-solve to $< 10^{-9}$ (`I2`).
- [ ] `M2_araim` stays strictly L2-Gaussian inside GTSAM (never stacks IRLS weights with unweighted Woodbury).
- [ ] End-to-end spoof detection, exclusion, and re-admission verified on `UrbanNav Medium-Urban-1` with injected gradual pull-off.

## Escape Hatch
Start with **single-satellite + constellation fault subsets** first. Add dual-satellite fault pairs only when unmonitored risk $P_{\text{NM}} > P_{\text{THRES}}$.

## Stretch Goals
- [ ] Windowed block downdate over $[t-L, t]$ for persistent multi-epoch ramps + `contaminated_prior` flag.
