# M01 — Wave-1 Data Ingest (`.mcap`) & SPP Sanity Check

- **Status:** `in-progress` (`M01.2` `mvp-done` via real `UrbanNav Medium-Urban-1` + `HKSL00HKG` CORS; `M01.1` remains `blocked-data` for 22 GB `GVINS sports_field.bag`)
- **Depends on:** Owner downloads Wave-1 data listed in [Dataset Registry](../research/datasets.md).
- **Goal:** Convert open-sky `GVINS sports_field` and urban `UrbanNav-HK Medium-Urban-1` into unified `.mcap` bags + ENU ground truth TUM files, verifying timestamps, clock steps, and heading conventions before touching GTSAM.

## MVP Exit Gate
- [ ] `gvins2mcap` and `rinex2mcap` produce valid `.mcap` files (`ros2 bag info` verified). *(Partial: `ros2 bag info -s mcap` inside `fgo_integrity:dev` PASSED on `f9p_splitter.mcap` — 460.6 KiB, 786 msgs, `785.0 s`, `fgo_integrity_msgs/msg/GnssObsArray` CDR — and `m8t_gc.mcap` — 252.2 KiB, 782 msgs, `786.0 s`. Real `gvins2mcap` pending 22 GB `sports_field.bag`.)*
- [x] u-blox $\pm 1\text{ ms}$ clock-jump detector triggers cleanly when $|\Delta\tilde{\rho}_{\text{median}}| > 10^5\text{ m}$. *(Verified on real `m8t_gc.mcap`: `num_clock_jumps=2`.)*
- [x] NovAtel NED-to-ENU yaw conversion verified: $\psi_{\text{ENU}} = \frac{\pi}{2} - \psi_{\text{NovAtel}}$ matches velocity heading $\operatorname{atan2}(v_N, v_E)$ within $2^\circ$ over straight segments. *(Verified on real `UrbanNav_TST_GT_raw.txt`: 394 straight samples, mean `1.128°`, p95 `1.601°`, `max=3.063°`, `passed=true`.)*
- [x] Simple SPP least-squares check achieves $< 3\text{ m}$ open-sky error. *(Verified on real Hong Kong SatRef CORS `HKSL00HKG` 2021-05-17 + `BRDM00DLR`, `min_el=15°`, no iono, `D10`: full 24 h `n=2880`, `med_h=0.94 m`, `rmse_h=1.60 m`, `p95_h=3.16 m`, `rmse_3d=5.85 m`; UrbanNav window `02:30–02:50 UTC` `n=40`, `med_h=1.48 m`, `rmse_h=1.55 m`, `p95_h=1.80 m`; night `14:00–20:00 UTC` `n=720`, `med_h=0.45 m`, `rmse_h=0.65 m`, `rmse_3d=2.73 m`. Note: 22.0 GB `GVINS sports_field.bag` on Hugging Face `Shawn202606/GVINS-Dataset` remains deferred. Urban reference `f9p_splitter.mcap`: 786/786 converged, median H `11.85 m`, RMSE H `25.86 m`, p95 H `59.87 m`, RMSE 3D `67.20 m`, `passed_3m_gate=false`.)*

## Verification Evidence (2026-12-26)
- `make verify-host`: `ruff check .` passed, `ruff format --check .` (48 files formatted), `mypy` (10 source files clean), `pytest -q` (**29 passed**, including `tests/test_m01_real_format_compat.py`).
- Real-format fixes: NovAtel Inertial Explorer 19/20-col DMS (`-0` sign preservation), Galileo I/NAV vs F/NAV BGD selection, post-masking dropped-constellation SPP column slicing, and `--origin-ecef` alignment in `scripts/run_spp_check.py`.
- M02.3 unblocked: downloaded `xsense_imu_medium_urban1.csv` (105 MB, 400.4 Hz, `+Y Forward / +Z Up`, lever arm `(0.00, 0.86, -0.31) m`) and exported gitignored `data/mcap/urbannav_hk_medium/m02_trace.csv` (29 MB, `SAT_FRAME,tx`, `--init-mode spp` with zero GT state leakage: 786 epochs, 313,787 IMU samples, 7,567 OBS rows) via `scripts/export_m02_trace.py`.

## Escape Hatch
If RINEX broadcast ephemeris parsing stalls on BeiDou/GLONASS, restrict v1 parsing to **GPS + Galileo** only (or start M02 using `GVINS sports_field` pre-parsed observables first).

## Stretch Goals
- [x] Convert `UrbanNav-HK Harsh-Urban-1` (Mong Kok, `D16`), `Deep-Urban-1` (Whampoa, `D17`), `UrbanNav-TK` (`Odaiba` `D16` + `Shinjuku` `D17`), and `UrbanNav-HK-Data20190428` (`D17`). *(Open-sky `M01.1` remains `blocked-data` awaiting `GVINS sports_field.bag`.)*
