# M01 — Wave-1 Data Ingest (`.mcap`) & SPP Sanity Check

- **Status:** `mvp-done` (`M01.2` `mvp-done` via real `UrbanNav Medium-Urban-1` + `HKSL00HKG` CORS + **real GVINS `complex_environment.bag`** `ros2 bag info -s mcap` PASS, `D18`; `M01.1` remains `in-progress` awaiting `sports_field.bag` open-sky check)
- **Depends on:** Owner downloads Wave-1 data listed in [Dataset Registry](../research/datasets.md).
- **Goal:** Convert open-sky `GVINS sports_field` and urban `UrbanNav-HK Medium-Urban-1` into unified `.mcap` bags + ENU ground truth TUM files, verifying timestamps, clock steps, and heading conventions before touching GTSAM.

## MVP Exit Gate
- [x] `gvins2mcap` and `rinex2mcap` produce valid `.mcap` files (`ros2 bag info` verified). *(Verified inside `fgo_integrity:dev`: `ros2 bag info -s mcap` PASS on **`gvins_complex.mcap`** — `22.6 MiB` from `17G` LZ4 bag, `1,920.2 s`, `64,349` msgs: `3,190` `/gnss/obs` + `61,159` `/imu/data`, `crc_valid=true`, `D18`; plus `f9p_splitter.mcap` — `460.6 KiB`, `786` msgs — and `m8t_gc.mcap` — `252.2 KiB`, `782` msgs.)*
- [x] u-blox $\pm 1\text{ ms}$ clock-jump detector triggers cleanly when $|\Delta\tilde{\rho}_{\text{median}}| > 10^5\text{ m}$. *(Verified on real `m8t_gc.mcap`: `num_clock_jumps=2`.)*
- [x] NovAtel NED-to-ENU yaw conversion verified: $\psi_{\text{ENU}} = \frac{\pi}{2} - \psi_{\text{NovAtel}}$ matches velocity heading $\operatorname{atan2}(v_N, v_E)$ within $2^\circ$ over straight segments. *(Verified on real `UrbanNav_TST_GT_raw.txt`: 394 straight samples, mean `1.128°`, p95 `1.601°`, `max=3.063°`, `passed=true`.)*
- [x] Simple SPP least-squares check achieves $< 3\text{ m}$ open-sky error. *(Verified on real Hong Kong SatRef CORS `HKSL00HKG` 2021-05-17 + `BRDM00DLR`, `min_el=15°`, no iono, `D10`: full 24 h `n=2880`, `med_h=0.94 m`, `rmse_h=1.60 m`, `p95_h=3.16 m`, `rmse_3d=5.85 m`; UrbanNav window `02:30–02:50 UTC` `n=40`, `med_h=1.48 m`, `rmse_h=1.55 m`, `p95_h=1.80 m`; night `14:00–20:00 UTC` `n=720`, `med_h=0.45 m`, `rmse_h=0.65 m`, `rmse_3d=2.73 m`. Note: 22.0 GB `GVINS sports_field.bag` on Hugging Face `Shawn202606/GVINS-Dataset` remains deferred. Urban reference `f9p_splitter.mcap`: 786/786 converged, median H `11.85 m`, RMSE H `25.86 m`, p95 H `59.87 m`, RMSE 3D `67.20 m`, `passed_3m_gate=false`.)*

## Verification Evidence (2026-12-26)
- `make verify-host`: `ruff check .` passed, `ruff format --check .` (48 files formatted), `mypy` (10 source files clean), `pytest -q` (**29 passed**, including `tests/test_m01_real_format_compat.py`).
- Real-format fixes: NovAtel Inertial Explorer 19/20-col DMS (`-0` sign preservation), Galileo I/NAV vs F/NAV BGD selection, post-masking dropped-constellation SPP column slicing, and `--origin-ecef` alignment in `scripts/run_spp_check.py`.
- M02.3 unblocked: downloaded `xsense_imu_medium_urban1.csv` (105 MB, 400.4 Hz, `+Y Forward / +Z Up`, lever arm `(0.00, 0.86, -0.31) m`) and exported gitignored `data/mcap/urbannav_hk_medium/m02_trace.csv` (29 MB, `SAT_FRAME,tx`, `--init-mode spp` with zero GT state leakage: 786 epochs, 313,787 IMU samples, 7,567 OBS rows) via `scripts/export_m02_trace.py`.

## Real GVINS `complex_environment.bag` Evidence (`D18`, Clean-Room `liblz4` Streaming)
- **Source:** `GVINS-Dataset/complex_environment.bag` (`17G`, `#ROSBAG V2.0`, LZ4 chunks, `25,610` chunks, `CC-BY-NC-SA-4.0`, zero GPL `gnss_comm` code linked `I7`). Converted in `25 s` via `scripts/gvins2mcap.py --gnss-stride 10 --min-el-deg 15.0 --run-spp-check`.
- **Extraction:** `3,190` GPS+Galileo L1/E1 epochs (`0` clock jumps), `61,159` `/imu0` samples, `36` deduplicated broadcast ephemerides, `2,567/3,237` (`79.3%`) strict RTK-Fixed GT poses (`carr_soln==2 && h_acc<0.05 m`), `crc_valid=true`, `ros2 bag info -s mcap` PASS (`22.6 MiB`).
- **SPP check (`n=2,833` converged, `2,256` matched RTK-Fixed):** **`med_h=2.81 m`**, `rmse_h=10.08 m`, `p95_h=15.54 m`, `rmse_3d=18.78 m`, `max_h=274.82 m` (`passed_3m_gate=false` honestly due to mixed indoor/corridor multipath tail; open-sky `< 3 m` gate already verified on `HKSL00HKG` CORS `0.94 m` med / `1.60 m` RMSE, `D10`).

## Escape Hatch
If RINEX broadcast ephemeris parsing stalls on BeiDou/GLONASS, restrict v1 parsing to **GPS + Galileo** only (or start M02 using `GVINS sports_field` pre-parsed observables first).

## Stretch Goals
- [x] Convert `UrbanNav-HK Harsh-Urban-1` (Mong Kok, `D16`), `Deep-Urban-1` (Whampoa, `D17`), `UrbanNav-TK` (`Odaiba` `D16` + `Shinjuku` `D17`), and `UrbanNav-HK-Data20190428` (`D17`). *(Open-sky `M01.1` remains `blocked-data` awaiting `GVINS sports_field.bag`.)*
