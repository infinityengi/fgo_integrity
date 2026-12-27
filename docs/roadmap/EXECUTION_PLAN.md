# Progressive Execution Plan (`docs/roadmap/EXECUTION_PLAN.md`)

> **Philosophy:** Engineering research projects stall when early plans are rigid. Every milestone here splits a **Minimum Viable Exit Gate** (unblocks the next stage immediately) from **Stretch Upgrades** (add later once the end-to-end pipeline works), and carries an explicit **Escape Hatch** if a bug or dataset quirk hits.

## Anti-Stall Operating Rules

1. **Read state, don't re-audit:** Start with `SPEC.md`, the Ledger below, and `HANDOFF.md` (if present).
2. **Vertical slice first:** Prefer a working GPS+Galileo end-to-end trace over a half-finished 4-constellation parser. Get `M0 -> M2` running end-to-end on real data before investing in `M3` deep learning.
3. **Two-attempt rule:** If a bug or verification gate fails after **two distinct fix attempts**, activate the milestone's **Escape Hatch** (log it in `docs/design/decisions.md`), or mark the row `blocked-data` / `blocked-agent` and continue to an unblocked lane.
4. **Separate code correctness from metric misses:** Never weaken a unit-test invariant (`I1–I8`). If an experimental method misses an accuracy/delay target on real data, record the honest number as a finding—do **not** stall tweaking hyperparameters indefinitely.

## Parallelizable Lanes (after M01 & M02)

- **Lane A (Core C++ Estimation & Integrity):** `M02 → M04`
- **Lane B (Interference & Optional LiDAR):** `M03` (does not block `M04`)
- **Lane C (Grey-Box ML & Conformal):** `M05` (trains off `M02`/`M04` parquet exports)
- **Lane D (Benchmarks & Portfolio Outputs):** `M06 → M07`

## Active Ledger

Status values: `todo`, `in-progress`, `mvp-done`, `verified`, `blocked-data`, `blocked-agent`.

| ID | Task | Deps | Escape Hatch | Status |
| :--- | :--- | :--- | :--- | :--- |
| **M00.1** | Repo skeleton, `SPEC.md`, `AGENTS.md`, `data/`, `papers/`, `deep_research/` | — | — | `mvp-done` |
| **M00.2** | Pure-Python Woodbury/ARAIM/clamping engine + synthetic spoof tests | M00.1 | — | `mvp-done` |
| **M00.3** | Portfolio SVGs + animated GIF + GitHub Pages (`zensical`) + CI | M00.2 | — | `mvp-done` |
| **M01.1** | Download Wave-1 (`GVINS sports_field`, `UrbanNav Medium-Urban-1`) | owner | Use `GVINS sports_field` alone first if RINEX ephem needs debug | `blocked-data` |
| **M01.2** | `gvins2mcap` / `rinex2mcap` / `gt2tum` + clock-jump & yaw checks | M01.1 | GPS+Galileo only initially; defer BeiDou/GLONASS | `mvp-done` |
| **M02.1** | Build `fgo_integrity_core` in Docker (Ubuntu 24.04 + GTSAM 4.3.0) | M00.3 | Fall back to apt GTSAM or pin 4.2.x if 4.3.0 build fails | `mvp-done` |
| **M02.2** | Pseudorange/Doppler/ImuFactor + `gtest` numerical Jacobians (`I1`) | M02.1 | Fix lever-arm rotation rate if `< 0.3 m` initially | `mvp-done` |
| **M02.3** | Headless `.mcap` runner achieving `M0_l2` HK-Medium ATE `< 5 m` | M01.2, M02.2 | Use `BatchFixedLagSmoother` instead of `IncrementalFixedLagSmoother` | `in-progress` |
| **M03.1** | Download FGI Jammertest 2025 + extract `jt25_*.yaml` profiles | owner | Start with parametric J/S & ramp YAML if SBF parsing is slow | `mvp-done` |
| **M03.2** | Observable-level `InterferenceInjector` + zero-attack identity test | M02.3 | Test on `M0_l2` replay before coupling LiDAR | `mvp-done` |
| **M03.3** | Optional `KISS-ICP` SE(3) relative-pose factor + degeneracy gate | M02.3 | Keep `lidar.enabled: false`; never block M04–M06 | `mvp-done` |
| **M04.1** | `M1_robust` (Barron/Cauchy IRLS + epoch-local GNC) | M02.3 | Barron loss alone first; add GNC if needed | `mvp-done` |
| **M04.2** | `M2_araim` C++ Woodbury monitor + FDE + bias freeze + `gtest` (`I2`) | M02.3 | Single-sat + constellation subsets before dual-sat pairs | `mvp-done` |
| **M05.1** | Feature parquet exporter with anchor-sat GT clock estimation | M04.2 | Train on `UrbanNav-Medium` alone (`uncert_ublox_mit.onnx`) | `mvp-done` |
| **M05.2** | Prior-conditioned NLL model + ONNX Runtime C++ clamp (`I3`, `I5`) | M05.1 | Tabular MLP/LightGBM first before `PyPose` sequence model | `mvp-done` |
| **M06.1** | Local 20-seed ablation matrix (`M0`–`M3`) + failure-mode plots | M03.2, M04.2 | Ship local matrix first; defer CLAIX 500-seed sweep | `mvp-done` |
| **M06.2** | Optional CLAIX Apptainer + Slurm 500-seed sweep for tail bounds | M06.1 | Only run when core pipeline is frozen | `mvp-done` |
| **M07.1** | Real-data Rerun `.rrd`, 6-page IEEE report, 10 slides, 75 s video | M06.1 | Keep synthetic demo labeled until real `.rrd` is generated | `mvp-done` |
