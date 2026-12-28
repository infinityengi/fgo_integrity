# fgo_integrity

![Animated real UrbanNav-HK Medium-Urban-1 gradual pull-off replay showing ENU trajectories, growing M3_hybrid HPL circle, error-vs-HPL timeline, and live polar GNSS skyplot](docs/assets/urbannav_replay_demo.gif)

*Real `UrbanNav-HK Medium-Urban-1` (Tsim Sha Tsui) GNSS/IMU replay under observable-level `gradual_pulloff` (`seed 42`, `t ∈ [150, 350] s`). Harsh-Urban-1 (Mong Kok) remains held out in `test` (`I6`).*

[![CI](https://github.com/infinityengi/fgo_integrity/actions/workflows/ci.yml/badge.svg)](https://github.com/infinityengi/fgo_integrity/actions/workflows/ci.yml)
[![Docs](https://github.com/infinityengi/fgo_integrity/actions/workflows/docs.yml/badge.svg)](https://infinityengi.github.io/fgo_integrity/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E.svg)](ros2_ws/src/)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)

**Integrity-aware GNSS/IMU/LiDAR factor-graph localization.** `fgo_integrity` is a clean-room, discrete-time fixed-lag factor-graph estimator (GTSAM 4.3.0 / ROS 2 Jazzy) equipped with **joint `(Pose3, Clock)` Woodbury Solution-Separation ARAIM Protection Levels**, FDE with IMU bias freeze, and a **monotone-clamped Student-t ONNX uncertainty & fault-prior aid** (`I3`, `I5`).

> **Project status — `v1.0.0` + real-data OOD verification (`M01`, `M03`, `M05`, `M06` `verified`; `M00`, `M04`, `M07` `mvp-done`; `M02` `in-progress`).**  
> Verified across **1,423 real-data runs** spanning `UrbanNav-HK Medium-Urban-1` (`M06.1` 366-job + `M06.2` 1,002-job / 500-seed), strictly held-out **Mong Kok** (`min=1,610.18 m`, `I6`) & **Whampoa** (`min=704.04 m`, `I6`, zero retraining), **live-RF FGI Jammertest 2025** (`1.4.6`/`3.1.3`/`2.2.5`, closing `D11`), cross-city zero-shot **Tokyo `Odaiba` & `Shinjuku`**, **real Velodyne HDL-32E ICP** on `UrbanNav-HK-Data20190428`, and **clean-room `GVINS` streaming** (`sports_field.bag` `22.0 GB → 17.6 MiB` open-sky SPP **`med_h=1.80 m / rmse_h=2.08 m PASS`**, `D20`; `complex_environment.bag` `17G → 22.6 MiB`, `med_h=2.81 m`, `D18`). Civil observable-level defensive research only; **not certified for safety-of-life navigation**.

---

## Real-Data Benchmark Highlights (`M06` / `M07`)

![Real UrbanNav-HK gradual pull-off error vs HPL timeline and Tier 2 20-seed delay and median HPL](docs/assets/m07_error_hpl_delay.svg)

| Subset | Variant | H-RMSE | H-Cov (IPS `n_eff` 95% CP) | HMI @ `AL_H=15 m` | Clean `NLL_H` |
| :--- | :--- | ---: | :---: | ---: | ---: |
| Clean (`zero_attack`) | `M0_l2` | 23.37 m | — | — | — |
| Clean (`zero_attack`) | `M1_robust` | 7.11 m | — | — | — |
| Clean (`zero_attack`) | `M2_araim` | 16.59 m | 4.20% (`[1.26, 9.98]%`) | 219 | 1,943.00 |
| Clean (`zero_attack`) | **`M3_hybrid`** | **5.92 m** | **96.69%** (`[90.38, 99.36]%`) | **0** | **10.38** |
| Tier 2 Attacked (80 runs) | `M2_araim` | 16.64–19.21 m | 5.13% (`[4.59, 5.72]%`) | 19,923 | — |
| Tier 2 Attacked (80 runs) | **`M3_hybrid`** | **6.32–6.87 m** | **97.66%** (`[97.24, 98.03]%`) | **75** | — |

- **187× lower clean `NLL_H`** (`1,943.00 → 10.38`) and **266× fewer urban HMI** (`19,923 → 75`) on pooled Tier 2 runs (`62,880` epochs).
- **Honest trade-offs:** `M3_hybrid` reports `0.0%` availability at tight `AL_H = 3 m` (urban F9P multipath), and residual ROC `AUC` drops under σ-inflation (`0.470` vs `0.595`). Full tables & failure modes: [`docs/results.md`](docs/results.md).

![M06 Real-Data Ablation Matrix](docs/assets/m06_ablation_matrix.svg)

![M06 Real-Data Stanford Integrity Grid](docs/assets/m06_stanford_grid.svg)

![M06 Mandatory Failure Modes](docs/assets/m06_failure_modes.svg)

![M06.2 Local 500-Seed Tail Bounds](docs/assets/m06_tail_bounds_500seed.svg)

![M08 Real-World OOD and Live FGI Jammertest 2025 Verification](docs/assets/m08_ood_and_jt25_verified.svg)

![M09 Held-Out Whampoa, Tokyo Shinjuku, and Real Velodyne HDL-32E Verification](docs/assets/m09_whampoa_shinjuku_lidar.svg)

- **500-seed local tail-bound sweep (`M06.2`, `1,002` jobs / `786,000` `M3_hybrid` epochs, `0` violations):** `broadband_jam` `98.36%` H-cov with **`0` HMI** (95% upper HMI bound **`7.62e-6` raw / `2.52e-5` IPS `n_eff`**); `gradual_pulloff` `94.26%` H-cov (`1,908` HMI, `5.04e-3` raw upper bound).
- **Held-out Mong Kok (`I6`, `min=1,610.18 m`, `2,312` epochs, zero retraining, `D16`):** `M3_hybrid` cuts clean H-med `22.61 → 7.94 m` (`19.28 m` RMSE, `I8` bit-exact) and `jt25_broadband_ramp` HMI₁₅ `1,063 → 298` (**3.6× fewer** than `M2_araim`), while honestly reporting OOD canyon-severity coverage drop (`96.7% → 71.5%` clean, `305` HMI₁₅).
- **Real FGI Jammertest 2025 (`1.4.6`/`3.1.3`/`2.2.5`, `--use-imu 0`, closing `D11`):** `M3_hybrid` achieves **`0` HMI** (`0.0%` avail, safely unavailable) across all 3 live-RF attacks; `M2_araim` crashes on `jam_146` (`22→1` sat) and emits `445`/`1,088` HMI on `meac_313`/`spoof_225`.
- **Cross-city zero-shot `UrbanNav-TK Odaiba` (`--use-imu 0`, `1,242` epochs):** `M3_hybrid` achieves `8.78 m` H-RMSE (`2.99 m` med), **`99.4%` H-cov**, **`0` HMI₁₅** (vs `M2_araim` `13.86 m` / `91.9%` / `48` HMI₁₅).
- **Gated LiDAR `SE(3)` factor (`M03.3`, real Velodyne HDL-32E `Data20190428`, `D17`):** `467/467` 10 Hz chained ICP scans (`r=0.997` forward, `0.261 m` med err, `0.13°` yaw err vs GT) cut `M3_hybrid` H-RMSE `32.83 → 10.65 m` (`V-RMSE 83.92 → 18.14 m`, `Av15 6.0% → 42.1%`, honest `HMI₁₅ 0 → 8`); injected `[150, 210] s` corridor slip (`λ_min=5.0`) is gated cleanly (`54/54` rej, `11.09 m` / `NLL_H 16.13` vs `52.34 m` / `NLL_H 219.9` ungated).
- **Held-out Whampoa (`Deep-Urban-1`, `min=704.04 m`, `1,535` epochs, `I8` bit-exact) & Tokyo `Shinjuku` (`2,096` epochs, `D17`):** Whampoa clean `M3_hybrid` `7.90 m` / `91.4%` CovH / `49` HMI₁₅ (vs `M2` `482`); `jt25_broadband_ramp` **`95.0%` CovAtk / `6` HMI₁₅** (vs `M2` `336`, **56× fewer**). Shinjuku zero-shot: `12.71 m` (`3.28 m` med), **`97.9%` CovH**, **`0` HMI₁₅**.
- **Real `GVINS` streaming (`M01` `verified`, `D18`/`D20`, `I7`):** clean-room stdlib `ctypes` `liblz4` indexed reader converts `sports_field.bag` (`22.0 GB` → `17.6 MiB` `sports_field.mcap`, `ros2 bag info -s mcap` PASS, `2,574` epochs, `47,035` IMU, `100%` RTK-Fixed, open-sky SPP **`med_h=1.80 m` / `rmse_h=2.08 m` `< 3 m` PASS**) and `complex_environment.bag` (`17G` → `22.6 MiB` `gvins_complex.mcap`, `3,190` epochs, SPP **`med_h=2.81 m`**).
- **Offline GT-replay Online ACI drift diagnostic (`M05` stretch, `D19`, strictly offline — never deployed online):** [`docs/assets/m09_aci_drift_diagnostic.svg`](docs/assets/m09_aci_drift_diagnostic.svg) quantifies OOD canyon-severity scale drift with hard `I5` clamp (`s_t >= 1.0`, `0` violations), lifting held-out Mong Kok H-coverage `71.54% → 94.77%` (`med_s=1.440`) and Whampoa `91.40% → 94.92%` (`med_s=1.070`).

---

## Architecture & Separated Ablation Ladder

![fgo_integrity system architecture diagram](docs/assets/architecture.svg)

![Sliding-window factor graph topology and Woodbury subset downdate](docs/assets/factor_graph.svg)

- **`M0_l2`:** Tightly coupled raw pseudorange + Doppler + `gtsam::ImuFactor` (+ optional `KISS-ICP` `SE(3)` delta), pure L2 Gaussian factors.
- **`M1_robust`:** `M0_l2` + Barron/Cauchy IRLS & epoch-local GNC (strictly separated so IRLS weights never corrupt unweighted Woodbury downdates, `D2`).
- **`M2_araim`:** Pure L2 Gaussian factors + hard exclusion + joint `(Pose3, Clock)` Woodbury SS-FDE & radial `HPL = hypot(PL_E, PL_N)`.
- **`M3_hybrid`:** `M2_araim` with monotone-clamped Student-t ONNX $\hat{\sigma}_i \ge \sigma_{\text{floor}}(\text{el}_i)$ and $\hat{P}_{\text{fault},i} \ge P_{\text{sat,min}}$, plus frozen split-conformal scaling $s_h = 1.325901, s_v = 1.774577 \ge 1$ (`I3`, `I5`).

---

## Quickstart (Host, Python 3.11 / 3.12 + `uv`)

```bash
git clone https://github.com/infinityengi/fgo_integrity.git
cd fgo_integrity

uv sync --extra dev --extra viz --extra data --extra docs
make verify-host                                        # ruff check + format + mypy (strict) + pytest
uv run --no-sync python scripts/audit_licenses.py       # automated I6/I7 clean-room audit
make demo                                               # synthetic 3D spoofing smoke benchmark
make docs                                               # strict GitHub Pages build via zensical
```

ROS 2 Jazzy + GTSAM 4.3.0 container: [`docker/Dockerfile`](docker/Dockerfile). Optional RWTH CLAIX Apptainer + Slurm 500-seed sweep scaffolding: [`hpc/README.md`](hpc/README.md).

---

## Progressive Roadmap

See [`docs/roadmap/STATUS.md`](docs/roadmap/STATUS.md) and [`docs/roadmap/EXECUTION_PLAN.md`](docs/roadmap/EXECUTION_PLAN.md) for MVP gates, escape hatches, and evidence.

| ID | Milestone | Focus | Status |
| :--- | :--- | :--- | :--- |
| **M00** | Scaffold & Synthetic Engine | Spec, Woodbury/ARAIM Python engine, tests, visuals, CI & Pages | `mvp-done` |
| **M01** | Wave-1 Data & SPP | `sports_field.mcap` (`med 1.80 m / RMSE 2.08 m PASS`, `D20`), `gvins_complex` (`D18`), `UrbanNav` & CORS | `verified` |
| **M02** | GTSAM TC Baseline (`M0_l2`) | C++20 core, `I1 < 1e-6`, `23.37 m` L2 (`D10`), `fgo_integrity_ros` lifecycle node | `in-progress` |
| **M03** | Injector & Gated LiDAR | `InterferenceInjector`, empirical JT25 (`D16`), `M03.3` gated `SE(3)` LiDAR (`D15`) | `verified` |
| **M04** | FDE & Woodbury ARAIM (`M1`/`M2`) | C++ Woodbury monitor (`I2 < 1e-9`), bias freeze, `M1` `7.11 m` / `M2` `16.59 m` | `mvp-done` |
| **M05** | Grey-Box ONNX & Conformal (`M3`) | `uncert_ublox_mit.onnx`, Student-t NLL, held-out Mong Kok & Tokyo OOD (`D16`) | `verified` |
| **M06** | Benchmarks & 500-Seed Sweep | 366-job + 1,002-job 500-seed + Mong Kok/JT25/Tokyo real-data suites (`D16`) | `verified` |
| **M07** | Visuals, Report & Release (`v1.0.0`) | Real replay GIF, SVGs, 6-p report, 10 slides, 75 s reel, audit, `v1.0.0` (`D14`, `D15`) | `mvp-done` |

---

## Synthetic Mathematical Verification (`M00` Reference)

![3-panel synthetic gradual spoofing pull-off verification figure](docs/assets/synthetic_spoof_demo.svg)

*Analytical 3D simulation (`fgo_integrity.synthetic_sim`) used to verify Woodbury, radial HPL, and safety-clamp invariants prior to real-data ingestion.*

---

## Repository Map

- [`SPEC.md`](SPEC.md) — Authoritative math, corrected GTSAM `Pose3` Jacobians, invariants `I1–I8`.
- [`docs/results.md`](docs/results.md) — Full `M06` real-data tables, CIs, failure modes, and `M00` synthetic reference.
- [`docs/LICENSE_AUDIT.md`](docs/LICENSE_AUDIT.md) — Clean-room Apache-2.0 (`I7`) & data hygiene (`I6`) audit report.
- [`report/fgo_integrity_report.tex`](report/fgo_integrity_report.tex) — 6-page IEEEtran technical report source (+ `report/Makefile`).
- [`slides/fgo_integrity_slides.md`](slides/fgo_integrity_slides.md) — 10-slide Marp presentation deck source.
- [`scripts/export_m07_rerun.py`](scripts/export_m07_rerun.py) — Rerun `.rrd` & pure-JSON 3D replay bundle exporter.
- [`hpc/README.md`](hpc/README.md) — Optional RWTH CLAIX Apptainer + Slurm 500-seed sweep template.
- [`ros2_ws/src/`](ros2_ws/src/) — `fgo_integrity_msgs`, pure C++20 `fgo_integrity_core`, and tested `fgo_integrity_ros` lifecycle node.
- [`src/fgo_integrity/`](src/fgo_integrity/) — Typed Python reference & NumPy/SciPy benchmark engine.
- [`data/`](data/README.md) — Dataset manifest URLs & licenses (no raw data committed).
- [`papers/`](papers/README.md) — Verified BibTeX bibliography (`references.bib`).

## License & Clean-Room Note

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Zero GPL code (`GVINS`, `gnss_comm`, `IC-GVINS`, `FAST-LIO2`, `GLIO`, `evo` Python API) and zero RWTH IRT `gnssFGO` code is included or linked.
