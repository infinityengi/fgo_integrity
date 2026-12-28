---
marp: true
theme: default
paginate: true
size: 16:9
---

# `fgo_integrity`

### Integrity-Aware Discrete Fixed-Lag GNSS/IMU Factor-Graph Localization & Woodbury ARAIM

**Om Prakash Sahu** · RWTH Aachen University · Apache-2.0 · ROS 2 Jazzy + GTSAM 4.3.0

*Civil defensive research only · Real data: UrbanNav-HK (TST, Mong Kok & Whampoa `I6`, real Velodyne HDL-32E) · FGI Jammertest 2025 · UrbanNav-TK (Odaiba & Shinjuku)*

---

## 2. Problem & Motivation

- Urban canyons induce severe NLOS multipath; RF attacks add jamming, meaconing, and gradual pull-offs.
- Robust M-estimation (IRLS/GNC) lowers trajectory RMSE, but emits **no calibrated Protection Level (PL)**.
- Nominal Gaussian ARAIM severely underbounds urban F9P errors (**4.2% clean H-coverage**, 219 HMI @ `AL_H = 15 m`).
- Mixing IRLS weights into unweighted Woodbury downdates breaks PSD exactness (`D2`).
- **Goal:** Clean-room Apache-2.0 stack enforcing hard invariants `I1–I8` with honest negative reporting.

---

## 3. Architecture & Separated Ablation Ladder

| Variant | Factor Graph Noise Model | Integrity / FDE Layer | Clean H-RMSE |
| :--- | :--- | :--- | ---: |
| **`M0_l2`** | Pure L2 Gaussian (`el`/`C/N0`) | None | 23.37 m |
| **`M1_robust`** | Barron/Cauchy IRLS + epoch GNC | Heuristic (no Woodbury PL) | 7.11 m |
| **`M2_araim`** | Pure L2 Gaussian + hard exclusion | Joint `(Pose3, Clock)` Woodbury SS-FDE | 16.59 m (4.2% cov) |
| **`M3_hybrid`** | Pure L2 + clamped ONNX (`I3`) | Woodbury SS-FDE + conformal `s ≥ 1` (`I5`) | **5.92 m (96.7% cov)** |

- Hard invariants: `I1 < 1e-6` · `I2 < 1e-9` · `I3` monotone clamp · `I4` radial HPL · `I5 s ≥ 1` · `I6 ≥ 500 m` · `I7` Apache-2.0 · `I8` SHA-256 exact.

---

## 4. Joint `(Pose3, Clock)` Woodbury ARAIM

- **IMU Topology (`D3`):** `gtsam::ImuFactor` + explicit `BetweenFactor<ConstantBias>` (avoids `CombinedImuFactor` double bias RW).
- **Joint Marginal:** Extract $P^{(0)}$ over $\{X(k), C(k)\}$ via `iSAM2::jointMarginalCovariance`.
- **Woodbury Downdate (`I2 < 1e-9`):**
  $$S_k = R_k - H_k P^{(0)} H_k^T \succ 0, \qquad P^{(k)} = P^{(0)} + P^{(0)} H_k^T S_k^{-1} H_k P^{(0)}$$
- **Radial `HPL` (`I4`):** 1D bisection for `PL_E, PL_N, PL_U`; combine via $\mathrm{HPL} = \sqrt{\mathrm{PL}_E^2 + \mathrm{PL}_N^2} \ge \max(\mathrm{PL}_E, \mathrm{PL}_N)$.
- **Starvation Sentinel (`D13`):** Exact `pl_max_m = 200.0 m` when `< 4` satellites remain.

---

## 5. Grey-Box Student-t ONNX & Split Conformal

- **Model (`D8`, `D12`):** `uncert_ublox_mit.onnx` (`10→32→16→2` float32 MLP, opset 13, MIT/Apache-2.0 clean, parity `3.21e-7 < 1e-5`).
- **Why Student-t beat Gaussian NLL:**
  - Quadratic Gaussian NLL over-inflated clean LOS (`11.5–13.2 m` med) → `117.97 m` H-RMSE drift.
  - Heavy-tailed **Student-t NLL (`ν = 2.0`) + damped diff-GN** kept `2.18 m` clean LOS vs `26.45 m` NLOS (**12.15× contrast**, 148× variance weight ratio).
- **Monotone Clamps (`I3`):** $\hat{\sigma}_i \ge \sigma_{\mathrm{floor}}(\mathrm{el}_i)$ and $\hat{P}_{\mathrm{fault},i} \ge P_{\mathrm{sat,min}}$ (`0/2,358` adversarial violations).
- **Frozen Split-Conformal (`I5`):** `cal [10, 130] s` → **`s_h = 1.325901`**, **`s_v = 1.774577`**.

---

## 6. Real-Data Benchmark Setup (`M06`)

- **Dataset:** `UrbanNav-HK Medium-Urban-1` (Tsim Sha Tsui, 786 epochs, u-blox F9P + Xsens IMU, NovAtel SPAN-CPT GT).
- **Splits & Geofence (`I6`):** `cal [10,130]s` / `val [145,360]s` (intra-route temporal holdout) / `train [375,786]s`; Mong Kok locked in `test` (bbox `700.06 m` / exact GT min `1,610.18 m ≥ 500 m`).
- **366-Job Sweep:** Tier 1 (`8×4 = 32`) + Tier 2 (`4×20×4 = 320`) + Tier 3 Failure Modes (`3×4 = 12`) + 2 `I8` repeatability probes.
- **oneTBB Pinning (`D13`):** `taskset -c` cut `load1` from `192 → 18.1` (`failed = 0`; pure NumPy+SciPy stats).
- **Disclosure (`D11`, `D18`, `D20`):** `jt25_*` profiles closed empirically in `D16`; clean-room `liblz4` streaming (`I7`) verifies GVINS `sports_field.bag` (`22.0 GB → 17.6 MiB`, open-sky SPP **`1.80 m` med / `2.08 m` RMSE PASS**) & `complex_environment.bag` (`17G → 22.6 MiB`, `2.81 m` med).

---

## 7. Tier 1 & Tier 2 Real-Data Results

![M06 Real-Data Ablation Matrix](../docs/assets/m06_ablation_matrix.svg)

- **Clean `zero_attack`:** `M3_hybrid` **`5.92 m`** H-RMSE (vs `7.11 m` `M1`, `16.59 m` `M2`, `23.37 m` `M0`).
- **Tier 2 (20 seeds × 4 attacks):** `M3_hybrid` mean H-RMSE **`6.32–6.87 m`**, `0.0` HMI on broadband/swept/`jt25_bb*`, `3.8` HMI / `14.4 s` delay on `gradual_pulloff`.

---

## 8. Stanford Integrity Grid & 187× NLL Gain

![M06 Real-Data Stanford Grid](../docs/assets/m06_stanford_grid.svg)

- **Clean (`n=786`, `n_eff=85.6`):** `M3` **`96.69%`** H-cov (`0` HMI) vs `M2` `4.20%` (`219` HMI).
- **Pooled Attacked (`n=62,880`, `n_eff=5,951`):** `M3` **`97.66%`** `[97.24, 98.03]%` (**`75` HMI**) vs `M2` `5.13%` (`19,923` HMI — **266× reduction**).
- **Clean Gaussian NLL:** Horizontal **`1,943.00 → 10.38` (187×)**; Vertical **`2,562.54 → 5.10` (502×)**.

---

## 9. Mandatory Failure Modes & Honest Caveats

![M06 Mandatory Failure Modes](../docs/assets/m06_failure_modes.svg)

- **`FM1` Coordinated slow pull-off (no LiDAR):** Common-mode ramp absorbed into clock bias (`M3` `5.92 m`, `0` HMI).
- **`FM2` Persistent fault (`140 s > 10 s` lag):** `M3` `12.73 m` atk RMSE, `12` urban HMI (vs `244` in `M2`).
- **`FM3` Starvation (`3` sats, `80 s`):** `M0` `82.29 m` vs `M3` `32.22 m`; switches cleanly to `pl_max = 200 m` sentinel (`25` edge HMI).
- **Honest caveats:** `0.0%` `M3` availability at tight `AL_H = 3 m`; residual ROC `AUC = 0.470` (`M3`) vs `0.595` (`M2`) under dynamic σ-inflation.

---

## 10. Real-World OOD Verification (`D16`) & Release

- **500-Seed Tail Bounds (`M06.2`, `786k` epochs):** `broadband_jam` **`0` HMI** (`7.62e-6` raw / `2.52e-5` `n_eff` 95% bound); `gradual_pulloff` `94.26%` cov (`1,908` HMI). All `I3–I5=0`, `I8` bit-exact.
- **Held-Out Mong Kok (`I6`, `min 1.61 km`, zero retraining):** Clean H-med `22.61 → 7.94 m`; `jt25_broadband_ramp` HMI₁₅ **`1,063 → 298`** (`3.6×`). Honest OOD shift: `71.5%` clean cov (`305` HMI₁₅).
- **Real FGI Jammertest 2025 (`1.4.6`/`3.1.3`/`2.2.5`, live RF):** `M3_hybrid` **`0` HMI** (`0.0%` avail); `M2_araim` crashes on `1.4.6` (`22→1` sat) & emits `445`/`1,088` HMI.
- **Tokyo Odaiba Zero-Shot (`--use-imu 0`):** `M3` `8.78 m` H-RMSE, **`99.4%` H-cov**, **`0` HMI₁₅** (vs `M2` `13.86 m` / `48` HMI).
- **Multi-Canyon & Real LiDAR (`D17`):** Whampoa (`min=704.04 m` `I6`) clean `M3` `7.90 m` / `91.4%` CovH / `49` vs `482` HMI₁₅ (`jt25`: `95.0%` CovAtk, `6` vs `336` HMI₁₅); Shinjuku `M3` `12.71 m` / `97.9%` CovH / `0` vs `160` HMI₁₅; real Velodyne HDL-32E (`467/467` scans, `r=0.997`) `32.83 → 10.65 m` (`Av15 6.0% → 42.1%`, honest `HMI₁₅ 0 → 8`), gated `11.09 m` (`54/54` rej) vs ungated `52.34 m`.
- **Release (`v1.0.0`, Apache-2.0):** `M01`/`M03`/`M05`/`M06` **`verified`**, `M00`/`M04`/`M07` `mvp-done`, `M02` `in-progress`; `M03.3` gated LiDAR (`λ_min<50`) + `fgo_integrity_ros` tested; `audit_licenses.py --check-public-ready` PASS (`0` `I6`/`I7`).

**`github.com/infinityengi/fgo_integrity` · `infinityengi.github.io/fgo_integrity`**
