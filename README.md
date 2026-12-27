# fgo_integrity

![Animated real UrbanNav-HK Medium-Urban-1 gradual pull-off replay showing ENU trajectories, growing M3_hybrid HPL circle, error-vs-HPL timeline, and live polar GNSS skyplot](docs/assets/urbannav_replay_demo.gif)

*Real `UrbanNav-HK Medium-Urban-1` (Tsim Sha Tsui) GNSS/IMU replay under observable-level `gradual_pulloff` (`seed 42`, `t ∈ [150, 350] s`). Harsh-Urban-1 (Mong Kok) remains held out in `test` (`I6`).*

[![CI](https://github.com/infinityengi/fgo_integrity/actions/workflows/ci.yml/badge.svg)](https://github.com/infinityengi/fgo_integrity/actions/workflows/ci.yml)
[![Docs](https://github.com/infinityengi/fgo_integrity/actions/workflows/docs.yml/badge.svg)](https://infinityengi.github.io/fgo_integrity/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E.svg)](ros2_ws/src/)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)

**Integrity-aware GNSS/IMU/LiDAR factor-graph localization.** `fgo_integrity` is a clean-room, discrete-time fixed-lag factor-graph estimator (GTSAM 4.3.0 / ROS 2 Jazzy) equipped with **joint `(Pose3, Clock)` Woodbury Solution-Separation ARAIM Protection Levels**, FDE with IMU bias freeze, and a **monotone-clamped Student-t ONNX uncertainty & fault-prior aid** (`I3`, `I5`).

> **Project status — `M00–M07` showcase complete (`mvp-done` on `M00`, `M03–M07`; `M01`/`M02` `in-progress`).**  
> The full 366-job real-data benchmark on `UrbanNav-HK Medium-Urban-1` passes all hard invariants (`I3=0, I4=0, I5=0, NaN=0`, bit-identical `I8` SHA-256). Civil observable-level defensive research only; **not certified for safety-of-life navigation**. Key honest caveats: `val [145, 360] s` is an intra-route temporal holdout (`D12`), and `jt25_*` profiles use `parametric_escape_hatch` (`D11`) pending raw FGI Jammertest 2025 SBF/RINEX download.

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

uv sync --extra dev --extra viz --extra docs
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
| **M01** | Wave-1 Data & SPP | `UrbanNav Medium-Urban-1` `.mcap` + CORS SPP `0.94 m` med (`GVINS` 22 GB deferred) | `in-progress` |
| **M02** | GTSAM TC Baseline (`M0_l2`) | C++20 `fgo_integrity_core`, `I1 < 1e-6`, real `23.37 m` L2 baseline (`D10`) | `in-progress` |
| **M03** | Injector & Optional LiDAR | `InterferenceInjector`, zero-attack identity, `jt25_*` (`D11`), `lidar: false` | `mvp-done` |
| **M04** | FDE & Woodbury ARAIM (`M1`/`M2`) | C++ Woodbury monitor (`I2 < 1e-9`), bias freeze, `M1` `7.11 m` / `M2` `16.59 m` | `mvp-done` |
| **M05** | Grey-Box ONNX & Conformal (`M3`) | `uncert_ublox_mit.onnx`, Student-t NLL, `I3`/`I5`/`I6`, `5.90 m` (`D12`) | `mvp-done` |
| **M06** | Benchmarks & Optional CLAIX | 366-job sweep, `FM1–FM3`, 4 SVGs, `I8` exact, `hpc/` scaffolding (`D13`) | `mvp-done` |
| **M07** | Visuals, Report & Release | Real replay GIF, `m07_*.svg`, 6-p report, 10 slides, 75 s reel, Rerun bundle, `I6/I7` audit (`D14`) | `mvp-done` |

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
- [`ros2_ws/src/`](ros2_ws/src/) — `fgo_integrity_msgs`, pure C++20 `fgo_integrity_core`, `fgo_integrity_ros` stub.
- [`src/fgo_integrity/`](src/fgo_integrity/) — Typed Python reference & NumPy/SciPy benchmark engine.
- [`data/`](data/README.md) — Dataset manifest URLs & licenses (no raw data committed).
- [`papers/`](papers/README.md) — Verified BibTeX bibliography (`references.bib`).

## License & Clean-Room Note

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Zero GPL code (`GVINS`, `gnss_comm`, `IC-GVINS`, `FAST-LIO2`, `GLIO`, `evo` Python API) and zero RWTH IRT `gnssFGO` code is included or linked.
