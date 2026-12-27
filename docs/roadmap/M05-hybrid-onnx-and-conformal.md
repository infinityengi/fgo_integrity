# M05 — Grey-Box ONNX Uncertainty/Prior Predictor & Conformal Scaling (`M3`)

- **Status:** `verified` (`M05.1` & `M05.2` verified on TST + strictly held-out Mong Kok `min=1,610.18 m` & Whampoa `min=704.04 m` geofences `I6` + cross-city zero-shot Tokyo Odaiba & Shinjuku with zero retraining, closing `D12` per `D16`/`D17`)
- **Depends on:** M04.
- **Goal:** Train a lightweight credibility-supervised per-satellite uncertainty & fault-prior predictor using anchor-satellite GT clock estimation and Cholesky-damped prior-conditioned NLL loss, export to ONNX Runtime C++ with strict physical floors (`I3`), and calibrate frozen split-conformal scale $s_{\text{off}} \ge 1$ (`I5`).

## MVP Exit Gate
- [x] Feature exporter verifies $\ge 500\text{ m}$ geofence buffer; Mong Kok stays strictly in `test` (`I6`). *(Verified via `data/splits.yaml` & `tests/test_m05_features.py`: `geofence_min_distance_m = 700.06 m >= 500 m`; real trajectory samples `1,625.0 m` from held-out `urbannav_hk_harsh_mongkok`; zero `.onnx`/`.parquet`/`.csv`/`.npz` tracked by git.)*
- [x] `uncert_ublox_mit.onnx` (trained strictly on MIT UrbanNav-Medium `train` split + synthetic attacks — Apache-2.0 clean, `D8`) passes Python-vs-C++ parity $< 10^{-5}$. *(Standard ONNX opset-13 float32 `10->32->16->2` MLP, 4.2 KB; 22 parity vectors incl. 16 real `val` obs + 6 adversarial extreme/NaN/Inf rows: `max_raw_rel = 3.21e-7`, `max_sig_rel = 4.77e-7`, `max_pf_err = 7.07e-9`.)*
- [x] Adversarial clamp test (`1e5` random inputs + NaN/Inf) proves `PL_M3 >= PL_floor` (`I3`, `I5`). *(Passed in both Python `tests/test_m05_model.py` and C++ `test_m05_hybrid.cpp`, plus pure-L2 Woodbury `< 1e-9` `I2`, radial HPL `I4`, bias freeze `D3`, bit-identical determinism `I8`, and **0 / 2,358** floor/conformal violations across all 3 real UrbanNav runs.)*

## Real-Data Verification (`UrbanNav Medium-Urban-1`, 786 epochs)

All variants are evaluated on identical real `UrbanNav-HK Medium-Urban-1` (`m02_trace.csv` + `gt_enu.tum`, 786 epochs, `eval_tum_ate.py` nearest-neighbor GT alignment). `M3_hybrid` uses `uncert_ublox_mit.onnx` trained strictly on Lap 2 `train [375,786] s` and frozen split-conformal scales calibrated strictly on clean Lap 1 `cal [10,130] s` (`n_cal = 121`, `alpha = 0.05`: **`s_h = 1.325901 >= 1.0`**, **`s_v = 1.774577 >= 1.0`**, `I5`). Out-of-sample `val [145,360] s` (`n = 216`) completely isolates the M03 `[150,350] s` attack windows from both `train` and `cal` with `>= 15 s` temporal guards (`> 10 s` lag window).

| Scenario | Variant | Full H-RMSE (m) | Full H-Med (m) | Atk-Win H-RMSE (m) | Post-Atk H-RMSE (m) | Mean / Med HPL (m) | Full H-Cov / V-Cov | FDE Excl (Tot / Atk) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Clean** | `M0_l2` | 23.37 | 11.09 | 10.78 | 24.31 | — | — | 0 / 0 |
| **Clean** | `M1_robust` | 7.11 | 5.62 | 7.36 | 5.56 | — | — | 0 / 0 |
| **Clean** | `M2_araim` | 16.59 | 9.20 | 8.74 | 11.98 | 2.86 / ~2.9 | 4.2% / 24.3% | 2,790 / 684 |
| **Clean** | **`M3_hybrid`** | **5.90** | **4.12** | **6.18** | **4.71** | 11.76 / 10.58 | **96.8% / 97.6%** | 174 / 9 |
| **`gradual_pulloff`** (`[150,350] s`, `(1,26)`, 60 m) | `M0_l2` | 24.14 | 13.80 | 16.23 | 24.34 | — | — | 0 / 0 |
| **`gradual_pulloff`** | `M1_robust` | 7.08 | 5.68 | 7.26 | 5.55 | — | — | 0 / 0 |
| **`gradual_pulloff`** | `M2_araim` | 21.23 | 14.84 | 26.90 | 12.33 | 2.85 / ~2.9 | 2.7% / 17.2% | 2,907 / 750 |
| **`gradual_pulloff`** | **`M3_hybrid`** | **6.32** | **4.59** | **7.62** | **4.71** | 12.09 / 10.85 | **96.7% / 96.7%** | 197 / 32 |
| **`instant_jump`** (`[150,300] s`, `(1,26)`, +35 m) | `M0_l2` | 23.88 | 12.89 | 16.09 | 23.24 | — | — | 0 / 0 |
| **`instant_jump`** | `M1_robust` | 6.58 | 5.39 | 4.68 | 5.52 | — | — | 0 / 0 |
| **`instant_jump`** | `M2_araim` | 17.32 | 9.18 | 14.61 | 11.54 | 2.99 / ~3.0 | 6.6% / 20.4% | 2,821 / 534 |
| **`instant_jump`** | **`M3_hybrid`** | **6.28** | **4.53** | **7.97** | **4.65** | 12.06 / 10.88 | **96.6% / 96.4%** | 197 / 32 |

### Split-Level Honest Reporting (`M3_hybrid`, Frozen `s_h = 1.325901`, `s_v = 1.774577`)

| Split (Window) | Role | Clean H-RMSE / H-Med | Clean H-Cov / V-Cov | `gradual_pulloff` H-Cov / V-Cov | `instant_jump` H-Cov / V-Cov |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`cal` (`[10,130] s`, `n=121`)** | Conformal calibration (clean) | `7.85 / 6.10 m` | `95.9% / 95.9%` *(raw `82.6% / 55.4%`)* | `95.9% / 95.9%` | `95.9% / 95.9%` |
| **`val` (`[145,360] s`, `n=216`)** | Out-of-sample temporal holdout | `6.13 / 4.24 m` | **`91.7% / 93.5%`** | `91.2% / 90.3%` *(atk `90.5% / 89.6%`)* | `90.7% / 89.4%` *(atk `91.4% / 84.8%`)* |
| **Full (`[0,786] s`, `n=786`)** | Includes Lap 2 `train` (`[375,786] s`) | `5.90 / 4.12 m` | `96.8% / 97.6%` | `96.7% / 96.7%` | `96.6% / 96.4%` |

**Honest scientific findings (`D12`):**
- **Closing the urban-canyon accuracy & PL gap:** While staying strictly pure L2 Gaussian inside GTSAM (`D2`), `M3_hybrid` cuts clean H-RMSE by **64.4%** vs `M2_araim` (`16.59 -> 5.90 m`) and **17.0%** vs `M1_robust` (`7.11 -> 5.90 m`), reduces FDE churn by **93.8%** (`2,790 -> 174`), lifts HPL coverage from `4.2%` to **`96.8%`** full / **`91.7%`** out-of-sample `val` (at `10.58 m` median HPL vs `2.9 m`), and recovers cleanly after attacks (`med |est_atk - est_clean|_H = 0.0003–0.0004 m`, `p95 = 0.017 m`).
- **Temporal vs geographic generalization caveat (closed `D16`/`D17`):** In the historical `D12` run, `val [145,360] s` was an **intra-route temporal holdout** (`>= 15 s` guards), where out-of-sample `val` coverage (`91.7% H / 93.5% V` clean; `84.8–91.4%` under active attack) dipped slightly below the nominal `95%` target under non-exchangeable urban multipath/attack shift. True geographic OOD validation is now closed on strictly held-out Mong Kok (`D16`), held-out Whampoa (`D17`), and cross-city zero-shot Tokyo Odaiba (`D16`) and Shinjuku (`D17`).

## Escape Hatch
Activated (`D12`): started with a **tabular MLP** (`10->32->16->2`, standard ONNX opset-13, Student-t heteroscedastic NLL + Cholesky-damped diff-GN) trained on `UrbanNav-Medium` (`uncert_ublox_mit.onnx`) with dual `#ifdef FGO_HAS_ONNX` + clean-room C++20 ONNX opset-13 evaluator before adding `PyPose` sequence models or `GSDC` pretraining.

## Stretch Goals
- [ ] Optional `uncert_multi_nc.onnx` (GSDC pretrained, clearly tagged non-commercial research).
- [x] Online ACI drift diagnostic curve in ground-truth replay mode only. *(Completed in `D19` — strictly offline GT replay, never deployed online per `SPEC.md` §5 / `D5`: `src/fgo_integrity/aci.py`, `tests/test_aci.py`, `scripts/run_aci_diagnostic.py`, `docs/assets/m09_aci_drift_diagnostic.svg`; `alpha=0.05, gamma=0.05, window=120 s`, `0` `I5` violations, `I8` exact. Held-out Mong Kok `n=2,312`: H `71.54% → 94.77%` (`med_s=1.440, p95_s=6.012`), V `63.32% → 93.86%` (`med_s=2.961`); held-out Whampoa `n=1,535`: H `91.40% → 94.92%` (`med_s=1.070, p95_s=4.254`), V `53.75% → 93.88%` (`med_s=2.610`).)*
- [x] Geographic out-of-distribution test evaluation on held-out `UrbanNav-HK Harsh-Urban-1` (Mong Kok, `I6`, `min=1,610.18 m`, `2,312` GT epochs, zero retraining, `D16`): `20/20` `ok` (`I3=I4=I5=NaN=0`, `I8` bit-exact), clean H-med `22.61 → 7.94 m` (`19.28 m` RMSE, `NLL_H 3,460.41 → 42.35`), `jt25_broadband_ramp` HMI₁₅ `1,063 → 298` (`3.6×`), honest OOD canyon-severity shift `71.5%` clean H-cov (`305` HMI₁₅). Cross-city zero-shot `UrbanNav-TK Odaiba` (`--use-imu 0`, `1,242` epochs): `8.78 m` H-RMSE, **`99.4%` H-cov**, **`0` HMI₁₅**. Extended in `D17`: held-out Whampoa (`Deep-Urban-1`, `min=704.04 m`, `1,535` epochs, `I8` bit-exact) clean `7.90 m` / `91.4%` CovH / `49` vs `482` HMI₁₅ (`jt25`: `95.0%` CovAtk, `6` vs `336` HMI₁₅); Tokyo Shinjuku (`--use-imu 0`, `2,096` epochs) `12.71 m` / **`97.9%` CovH** / **`0` HMI₁₅**.
