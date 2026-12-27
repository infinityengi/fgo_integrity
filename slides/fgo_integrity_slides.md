---
marp: true
theme: default
paginate: true
size: 16:9
---

# `fgo_integrity`

### Integrity-Aware Discrete Fixed-Lag GNSS/IMU Factor-Graph Localization & Woodbury ARAIM

**Om Prakash Sahu** · RWTH Aachen University · Apache-2.0 · ROS 2 Jazzy + GTSAM 4.3.0

*Civil defensive research only · Real data: UrbanNav-HK Medium-Urban-1 (Tsim Sha Tsui) · Mong Kok held out (`I6`)*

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
- **Splits & Geofence (`I6`):** `cal [10,130]s` / `val [145,360]s` (intra-route temporal holdout) / `train [375,786]s`; Mong Kok locked in `test` (`min 700.06 m ≥ 500 m`).
- **366-Job Sweep:** Tier 1 (`8×4 = 32`) + Tier 2 (`4×20×4 = 320`) + Tier 3 Failure Modes (`3×4 = 12`) + 2 `I8` repeatability probes.
- **oneTBB Pinning (`D13`):** `taskset -c` cut `load1` from `192 → 18.1` (`failed = 0`; pure NumPy+SciPy stats).
- **Disclosure (`D11`):** `jt25_*` profiles labeled `parametric_escape_hatch`.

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

## 10. `v1.0.0` Clean-Room Verification & Next Steps

- **Verified Invariants:** `M06.1` (`364` runs) + `M06.2` local 500-seed sweep (`1,000` runs / `786,000` epochs) pass **`I3=0, I4=0, I5=0, NaN=0`**; all `I8` probes match SHA-256 bit-for-bit.
- **500-Seed Tail Bounds (`M06.2`):** `broadband_jam` `0` HMI (`7.62e-6` raw / `2.52e-5` IPS `n_eff` 95% upper bound); `gradual_pulloff` `94.26%` cov (`1,908` HMI).
- **Gated LiDAR (`M03.3`) & ROS 2 Node:** `λ_min < 50` rejects `61/61` corrupt epochs (`5.17 m`, `0` HMI vs `182.72 m` ungated); `fgo_integrity_ros` lifecycle node passes `colcon build` & `ctest`.
- **Clean-Room Release (`v1.0.0`):** `scripts/audit_licenses.py --check-public-ready` passes (`0` `I6`/`I7` violations, `deep_research/` untracked). Next: unlock Mong Kok (`I6`), raw Jammertest SBF/RINEX, real `UrbanLoco-HK` LiDAR.

**`github.com/infinityengi/fgo_integrity` · `infinityengi.github.io/fgo_integrity`**
