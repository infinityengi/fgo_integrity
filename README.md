# fgo_integrity

![Animated synthetic smoke replay showing trajectory drift of M0_l2 vs integrity-aware M3_hybrid with color-coded HPL circle](docs/assets/spoof_replay_demo.gif)

*M00 analytical synthetic verification replay (not real UrbanNav/Jammertest data; HPL circle scaled 2.2× for visibility).*

[![CI](https://github.com/infinityengi/fgo_integrity/actions/workflows/ci.yml/badge.svg)](https://github.com/infinityengi/fgo_integrity/actions/workflows/ci.yml)
[![Docs](https://github.com/infinityengi/fgo_integrity/actions/workflows/docs.yml/badge.svg)](https://infinityengi.github.io/fgo_integrity/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E.svg)](ros2_ws/src/)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)

**Integrity-aware GNSS/IMU/LiDAR factor-graph localization.** `fgo_integrity` is a clean-room, discrete-time fixed-lag factor-graph estimator (GTSAM 4.3+ / ROS 2 Jazzy) equipped with **joint `(Pose3, Clock)` Woodbury Solution-Separation ARAIM Protection Levels**, FDE with IMU bias freeze, and an optional **monotone-clamped ML uncertainty & fault-prior aid** (`ONNX Runtime`).

> **Project status — Active development (`M00` complete).**  
> The pure-Python Woodbury/ARAIM/clamping engine, unit tests (`I2–I5`, `I8`), ROS 2 message/core C++20 headers, progressive roadmap, dataset/paper registries, and CI/Pages pipeline are live. **Real-data evaluations on UrbanNav-HK & FGI Jammertest 2025 are scheduled in `M01–M06`.** Civil defensive simulation only; not certified for safety-of-life navigation.

---

## Architecture

![fgo_integrity system architecture diagram](docs/assets/architecture.svg)

![Sliding-window factor graph topology and Woodbury subset downdate](docs/assets/factor_graph.svg)

### Separated Ablation Ladder (`SPEC.md`)
- **`M0_l2`:** Tightly coupled raw pseudorange + Doppler + `gtsam::ImuFactor` (+ optional `KISS-ICP` `SE(3)` delta), pure L2 Gaussian factors.
- **`M1_robust`:** `M0_l2` + Barron/Cauchy IRLS & epoch-local GNC (heuristic outlier baseline; kept strictly separate so IRLS weights never corrupt unweighted Woodbury downdates).
- **`M2_araim`:** Pure L2 Gaussian factors + hard exclusion + joint `(Pose3, Clock)` Woodbury Solution-Separation FDE & radial `HPL = hypot(PL_E, PL_N)`.
- **`M3_hybrid`:** `M2_araim` with monotone-clamped ONNX $\hat{\sigma}_i \ge \sigma_{\text{floor}}(\text{el}_i)$ and $\hat{P}_{\text{fault},i} \ge P_{\text{sat,min}}$, plus frozen offline split-conformal inflation $s \ge 1$ (`I3`, `I5`).

---

## Synthetic Verification Preview (`M00` Only)

![3-panel synthetic gradual spoofing pull-off verification figure](docs/assets/synthetic_spoof_demo.svg)

![2-panel synthetic Stanford integrity diagram preview](docs/assets/stanford_synthetic_preview.svg)

*Both figures come from `scripts/generate_portfolio_assets.py` running `fgo_integrity.synthetic_sim` — an analytical 3D simulation used strictly to verify the Woodbury, radial HPL, and safety-clamp math before real data ingest (`M01`).*

---

## Quickstart (Host, Python 3.11 / 3.12 + `uv`)

```bash
git clone https://github.com/infinityengi/fgo_integrity.git
cd fgo_integrity

uv sync --extra dev --extra viz --extra docs
make verify-host   # ruff check + format + mypy (strict) + pytest
make demo          # run synthetic 3D spoofing smoke benchmark (JSON summary)
make assets        # regenerate all SVGs + animated GIF in docs/assets/
make docs          # strict GitHub Pages build via zensical
```

ROS 2 Jazzy + GTSAM 4.3.0 container definition lives in [`docker/Dockerfile`](docker/Dockerfile), and the optional RWTH CLAIX Slurm array template lives in [`slurm/`](slurm/README.md).

---

## Progressive Roadmap

Each milestone separates an **MVP exit gate** from **stretch goals** with explicit **escape hatches** so bugs or dataset quirks never block progress. See [`docs/roadmap/STATUS.md`](docs/roadmap/STATUS.md) and [`docs/roadmap/EXECUTION_PLAN.md`](docs/roadmap/EXECUTION_PLAN.md).

| ID | Milestone | Focus | Status |
| :--- | :--- | :--- | :--- |
| **M00** | Scaffold & Synthetic Engine | Spec, Woodbury/ARAIM Python engine, tests, visuals, CI & Pages | `mvp-done` |
| **M01** | Wave-1 Data & SPP | Convert `GVINS sports_field` + `UrbanNav Medium-Urban-1` to `.mcap` | `todo` |
| **M02** | GTSAM TC Baseline (`M0_l2`) | C++20 `fgo_integrity_core`, Jacobian tests (`I1`), headless runner | `todo` |
| **M03** | Injector & Optional LiDAR | Jammertest-25 calibrated attacks + optional `KISS-ICP` factor | `todo` |
| **M04** | FDE & Woodbury ARAIM (`M1`/`M2`) | C++ Woodbury monitor, FDE state machine, bias freeze | `todo` |
| **M05** | Grey-Box ONNX & Conformal (`M3`) | Credibility-supervised uncertainty/prior + ORT C++ clamp (`I3`, `I5`) | `todo` |
| **M06** | Benchmarks & Optional CLAIX | 20-seed local ablations + optional 500-seed Slurm sweep | `todo` |
| **M07** | Visuals, Report & Release | Real `.rrd` replay, 6-page IEEE report, 10 slides, 75 s reel | `todo` |

---

## Repository Map

- [`SPEC.md`](SPEC.md) — Authoritative math, corrected GTSAM `Pose3` Jacobians, invariants `I1–I8`.
- [`AGENTS.md`](AGENTS.md) — Session startup & clean-room rules for AI coding agents.
- [`data/`](data/README.md) — Curated dataset links, Wave 1–3 order, licenses, preprocessing traps (no data committed).
- [`papers/`](papers/README.md) — Verified bibliography (`references.bib`) spanning classic foundations to 2026 (`arXiv:2610.32259`, `arXiv:2605.06100`).
- [`deep_research/`](deep_research/README.md) — Archived pre-build blueprint and critical errata review.
- [`ros2_ws/src/`](ros2_ws/src/) — `fgo_integrity_msgs`, pure C++20 `fgo_integrity_core`, `fgo_integrity_ros` stub.
- [`src/fgo_integrity/`](src/fgo_integrity/) — Typed Python reference package (Woodbury, ARAIM, clamps, synthetic smoke).

---

## License & Clean-Room Note

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). No GPL code (`GVINS`, `gnss_comm`, `IC-GVINS`, `FAST-LIO2`, `GLIO`, `evo` Python API) and no RWTH IRT `gnssFGO` code is included or linked.
