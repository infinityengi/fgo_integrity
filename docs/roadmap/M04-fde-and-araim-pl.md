# M04 — Classical Robustness (`M1`) & Woodbury ARAIM Integrity (`M2`)

- **Status:** `mvp-done` (`M04.1` `M1_robust` and `M04.2` `M2_araim` verified in Docker `fgo_integrity:dev` and on real `UrbanNav Medium-Urban-1`)
- **Depends on:** M02 (and M03 for full attack sweeps).
- **Goal:** Implement `M1_robust` (separate Barron/Cauchy IRLS baseline) and `M2_araim` (pure L2 Gaussian GTSAM factors + joint `(Pose3, Clock)` Woodbury Solution-Separation FDE + radial `HPL`/`VPL` + IMU bias freeze during `STATE_ALERT`).

## MVP Exit Gate
- [x] `gtest` verifies C++ Woodbury downdate against full linear re-solve to $< 10^{-9}$ (`I2`). *(Docker `fgo_integrity:dev` `ctest` **4/4 passed**: `test_woodbury_cpp`, `test_araim_m04`, `test_m04_engine`, `test_factors`; radial `HPL = hypot(PL_E, PL_N)` `I4` verified to `1.1e-6` across all 786 real epochs.)*
- [x] `M2_araim` stays strictly L2-Gaussian inside GTSAM (never stacks IRLS weights with unweighted Woodbury, `D2`); zero `CombinedImuFactor` usage (`ImuFactor` + explicit `BetweenFactor<ConstantBias>` + `STATE_ALERT` bias freeze, `D3`).
- [x] End-to-end spoof detection, exclusion, and re-admission verified on `UrbanNav Medium-Urban-1` with injected `gradual_pulloff` and `instant_jump` (bit-identical determinism `I8` verified across repeat `M2_araim` runs).

## Real-Data Verification (`UrbanNav Medium-Urban-1`, 786 epochs)

| Scenario | Variant | Full H-RMSE (m) | Full H-Med (m) | Atk-Win H-RMSE (m) | Post-Atk H-RMSE (m) | Mean HPL (m) | H-Cov / V-Cov | FDE Excl (Tot / Atk) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Clean** | `M0_l2` | 23.37 | 11.09 | 10.78 | 24.31 | — | — | 0 / 0 |
| **Clean** | `M1_robust` | 7.11 | 5.62 | 7.36 | 5.56 | — | — | 0 / 0 |
| **Clean** | `M2_araim` | 16.59 | 9.20 | 8.74 | 11.98 | 2.86 | 4.2% / 24.3% | 2,790 / 684 |
| **`gradual_pulloff`** (`[150,350] s`, `(1,26)`, 60 m) | `M0_l2` | 24.14 | 13.80 | 16.23 | 24.34 | — | — | 0 / 0 |
| **`gradual_pulloff`** | `M1_robust` | 7.08 | 5.68 | 7.26 | 5.55 | — | — | 0 / 0 |
| **`gradual_pulloff`** | `M2_araim` | 21.23 | 14.84 | 26.90 | 12.33 | 2.85 | 2.7% / 17.2% | 2,907 / 750 |
| **`instant_jump`** (`[150,300] s`, `(1,26)`, +35 m) | `M0_l2` | 23.88 | 12.89 | 16.09 | 23.24 | — | — | 0 / 0 |
| **`instant_jump`** | `M1_robust` | 6.58 | 5.39 | 4.68 | 5.52 | — | — | 0 / 0 |
| **`instant_jump`** | `M2_araim` | 17.32 | 9.18 | 14.61 | 11.54 | 2.99 | 6.6% / 20.4% | 2,821 / 534 |

**Honest scientific findings (`D11`):**
- **Accuracy & re-admission:** `M1_robust` cuts clean H-RMSE by 69.6% (`23.37 -> 7.11 m`) and `M2_araim` cuts clean H-RMSE by 29.0% (`23.37 -> 16.59 m`). After attack clearance, `M2_araim` re-admits cleanly and converges back to the clean trajectory (`gradual_pulloff` `t > 370 s`: median `|est_atk - est_clean|_H = 0.052 m`; `instant_jump` `t > 320 s`: median `0.053 m`, p95 `0.33 m`).
- **Urban-canyon FDE saturation & nominal PL underbounding:** Heavy HK urban NLOS triggers `M2_araim` alerts on 786/786 clean epochs and saturates `max_fde_exclusions=4` on 528/786 epochs; simultaneous NLOS + slow-ramp pull-off on anchor sat `(1,26)` exceeds the 4-sat budget (`8.74 -> 26.90 m` in-window H-RMSE). Nominal Gaussian HPL (`~2.9 m`) achieves only `2.7–6.6%` H-coverage, directly motivating `M05` `M3_hybrid` (monotone-clamped learned uncertainty `I3` + split-conformal inflation `I5`).

## Escape Hatch
Start with **single-satellite + constellation fault subsets** first. Add dual-satellite fault pairs only when unmonitored risk $P_{\text{NM}} > P_{\text{THRES}}$.

## Stretch Goals
- [ ] Windowed block downdate over $[t-L, t]$ for persistent multi-epoch ramps + `contaminated_prior` flag.
