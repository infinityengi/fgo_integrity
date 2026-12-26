# Project Overview & Timeline (`docs/roadmap/OVERVIEW.md`)

A short, human-readable map of `fgo_integrity`: its 4 phases, milestones (`M00`–`M07`), realistic time estimates, and major coded terms. For live milestone status see [`STATUS.md`](STATUS.md); for the granular sub-task ledger (`M00.1`–`M07.1`) see [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md).

---

## Code Key (Major Coded Terms)

Two `M*` naming schemes appear throughout the repo—keep them distinct:

- **Milestones (`M00`–`M07`):** Project build stages (sub-tasks use decimals like `M01.1`, `M02.3`).
- **Estimator Variants (`M0`–`M3`):** The 4 separated models compared in ablations (built across `M02`, `M04`, `M05`):
  - **`M0_l2` (`M0`):** Tightly coupled GNSS+IMU factor graph, pure L2 Gaussian noise (no fault handling).
  - **`M1_robust` (`M1`):** `M0_l2` + Barron/Cauchy IRLS / GNC robust kernels (heuristic outlier down-weighting; no formal protection level).
  - **`M2_araim` (`M2`):** Pure L2 Gaussian graph + hard fault exclusion (`FDE`) + joint `(Pose3, Clock)` Woodbury Solution-Separation `ARAIM` protection levels (`HPL`/`VPL`) + IMU bias freeze.
  - **`M3_hybrid` (`M3`):** `M2_araim` + monotone-clamped `ONNX` ML uncertainty/fault priors + frozen split-conformal inflation ($s \ge 1$).

| Term | Meaning |
| :--- | :--- |
| **`I1`–`I8`** | Hard math, safety-clamp, leakage, license, and determinism invariants (never weakened; see [Specification](../design/spec.md)) |
| **`D1`–`D12`** | Logged architectural decisions and pivots in [Decisions](../design/decisions.md) |
| **`MVP Gate`** | Minimum exit bar required to mark a milestone `mvp-done` and unblock the next stage |
| **`Escape Hatch`** | Pre-approved fallback triggered after 2 failed attempts so work never stalls |
| **`SPP`** | Single-Point Positioning sanity check on raw GNSS observations |
| **`MCAP`** | Unified ROS 2 bag format for sensor/GNSS playback |
| **`FDE`** | Fault Detection & Exclusion (identifies and removes spoofed/faulted satellites) |
| **`HPL` / `VPL`** | Horizontal / Vertical Protection Levels (radial `HPL = hypot(PL_E, PL_N)`) |
| **`ORT`** | ONNX Runtime C++ inference engine for `M3_hybrid` |
| **`CLAIX`** | Optional RWTH Aachen HPC cluster used only for large Slurm sweeps |

---

## Time Budget at a Glance

- **Already complete:** `M00` (`mvp-done`).
- **First real end-to-end integrity milestone (`M01 + M02 + M04`):** **~12–20 focused days** (~2.5–4 weeks full-time) — gets `M0_l2`, `M1_robust`, and `M2_araim` running on real UrbanNav data before ML.
- **Full MVP (`M01`–`M07`):** **~26–43 focused working days** (**~5–9 weeks full-time**, or **~10–16 weeks part-time** at ~15 hrs/week).
- **Optional Stretch Add-ons (`M01`–`M07`):** **+19–31 extra days** (+3–6 weeks full-time) for LiDAR, 500-seed CLAIX, PyPose/GSDC, and video (excluding `M00`'s optional `+1–2 d` Rerun web preview). Strictly optional after MVP works.

> *Note:* Estimates assume solo work with AI coding assistance. The biggest real-world time sinks are dataset downloads and RINEX quirks (`M01`), Docker/GTSAM C++ debugging (`M02`), and writing/polishing figures and the report (`M07`).

---

## 4 Phases & Milestones (`M00`–`M07`)

*After `M02`, `M03` (attack injector) and `M04` (integrity monitor) can run in parallel.*

| Phase | ID | Milestone | Builds | MVP Effort | Stretch Add-on | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1 — Foundation & Real Data** | **M00** | [Scaffold & Synthetic Engine](M00-scaffold-and-toy.md) | Repo, spec, Python Woodbury/ARAIM engine, synthetic visuals, CI/Pages | Done (~1–2 d equiv) | +1–2 d (Rerun web preview) | `mvp-done` |
| **1 — Foundation & Real Data** | **M01** | [Wave-1 Data & SPP](M01-data-and-spp.md) | `GVINS sports_field` + `UrbanNav Medium-Urban-1` → `.mcap`, clock/yaw/SPP checks | 2–4 d | +2–3 d (Mong Kok, Deep-Urban, Tokyo) | `in-progress` |
| **2 — Core C++, Attacks & Integrity** | **M02** | [GTSAM TC Baseline (`M0_l2`)](M02-gtsam-tc-baseline.md) | Docker (Ubuntu 24.04 + GTSAM 4.3), C++20 `fgo_integrity_core`, `I1` tests, runner → **`M0_l2`** | 5–8 d | +2–3 d (live ROS 2 Jazzy node) | `in-progress` |
| **2 — Core C++, Attacks & Integrity** | **M03** | [Injector & Optional LiDAR](M03-injector-and-lidar.md) | FGI Jammertest 2025 profiles (`jt25_*.yaml`), bit-identical injector (`I8`), 5 attack YAMLs | 3–5 d (`lidar: false`) | +4–6 d (`KISS-ICP` LiDAR + degeneracy) | `mvp-done` |
| **2 — Core C++, Attacks & Integrity** | **M04** | [FDE & Woodbury ARAIM (`M1`/`M2`)](M04-fde-and-araim-pl.md) | Separate `M1_robust` (IRLS/GNC) + `M2_araim` (Woodbury `I2`, FDE, bias freeze, `I4`) → **`M1`**, **`M2`** | 5–8 d | +2–4 d (dual-sat pairs, window downdate) | `mvp-done` |
| **3 — Hybrid ML Safety Aid** | **M05** | [Grey-Box ONNX & Conformal (`M3`)](M05-hybrid-onnx-and-conformal.md) | Geofenced parquet (`I6`), anchor-sat clock fit, `uncert_ublox_mit.onnx`, ORT clamps (`I3`/`I5`) → **`M3`** | 4–7 d (MLP/LightGBM) | +4–7 d (`PyPose` diff-GN, GSDC, ACI) | `mvp-done` |
| **4 — Benchmarks, Report & Release** | **M06** | [Benchmarks & Optional CLAIX](M06-headless-bench-and-claix.md) | Local 20-seed ablation matrix (`M0`–`M3`), failure-mode plots, CIs & $n_{\text{eff}}$ | 3–5 d | +3–5 d (CLAIX Apptainer + 500-seed sweep) | `todo` |
| **4 — Benchmarks, Report & Release** | **M07** | [Visuals, Report & Release](M07-visuals-report-and-release.md) | Real-data figures, Mong Kok GIF, 6-page IEEE report, 10 slides, cleanup, `v1.0.0` (`I7`) | 4–6 d | +2–3 d (embedded `.rrd`, 75 s MP4 reel) | `todo` |

---

## Quick Progress Checklist

- [x] **M00** — *MVP Gate:* Python Woodbury `< 1e-10` (`I2`), radial `HPL` (`I4`), clamps (`I3`/`I5`), smoke (`I8`), SVGs/GIF, CI & Pages live. *(Escape Hatch: none — complete.)*
- [ ] **M01** — *MVP Gate:* Valid `.mcap` bags from [Dataset Registry](../research/datasets.md), clock-jump check, yaw `< 2°`, open-sky SPP `< 3 m`. *(`M01.2` `mvp-done`: `ros2 bag info` OK, yaw `1.13°`, clock-jump `2`, real open-sky `HKSL00HKG` CORS SPP `0.94 m` med / `1.60 m` RMSE. `M01.1` `blocked-data` for 22 GB `GVINS sports_field.bag`.)*
- [ ] **M02** — *MVP Gate:* Docker builds, `gtest` Jacobians `< 1e-6` (`I1`), `M0_l2` HK-Medium ATE `< 5 m`. *(`M02.1`/`M02.2` `mvp-done`; real `M02.3` deterministic run PASS at `23.37 m` H-RMSE / `11.09 m` H-median — pure L2 urban multipath shortfall logged as `D10`, unblocking `M03`/`M04`.)*
- [x] **M03** — *MVP Gate:* Zero-attack identity (`I8`), 5 attack YAMLs, `jt25_*.yaml` profiles extracted. *(`mvp-done`: 41/41 pytest, byte-identical SHA-256 on real `m02_trace.csv`, parametric escape hatch `D11` for `jt25_*.yaml`, `lidar.enabled: false`.)*
- [x] **M04** — *MVP Gate:* C++ Woodbury `< 1e-9` (`I2`), pure L2 `M2_araim`, real-bag spoof detection & exclusion. *(`mvp-done`: 4/4 Docker `ctest`, real UrbanNav `M0_l2` `23.37 m` vs `M1_robust` `7.11 m` vs `M2_araim` `16.59 m`, pull-off/jump re-admission verified; nominal PL urban underbounding logged in `D11`.)*
- [x] **M05** — *MVP Gate:* `>= 500 m` geofence (`I6`), `uncert_ublox_mit.onnx` ORT parity `< 1e-5`, clamp proof (`I3`/`I5`). *(`mvp-done`: 53/53 pytest, 5/5 Docker `ctest`, `I6` min `700.06 m`, opset-13 parity `3.21e-7`, `1e5` clamps PASS, real UrbanNav `M3_hybrid` `5.90 m` H-RMSE / `96.8%` full & `91.7%` `val` H-cov with frozen `s_h=1.326, s_v=1.775`, `D12`.)*
- [ ] **M06** — *MVP Gate:* Local 20-seed ablation Parquet + mandatory failure-mode plots with honest CIs. *(Escape Hatch: ship local matrix; defer CLAIX 500-seed sweep.)*
- [ ] **M07** — *MVP Gate:* Real Stanford/HPL figures, real Mong Kok GIF, report/slides, pre-public cleanup, `v1.0.0` (`I7`). *(Escape Hatch: keep synthetic demo labeled until real `.rrd` is ready.)*

---

## How to Use This Doc

- Check off boxes here alongside updating [`STATUS.md`](STATUS.md) and [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md).
- **Two-attempt anti-stall rule:** After 2 failed fix attempts, activate the milestone's Escape Hatch and log it in [`decisions.md`](../design/decisions.md).
- Only promote a milestone to `verified` with reproducible real-dataset evidence.
