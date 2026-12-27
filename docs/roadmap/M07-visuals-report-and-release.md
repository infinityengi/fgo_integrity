# M07 — Rerun `.rrd` Replay, 6-Page IEEE Report, Slides & Release

- **Status:** `mvp-done`
- **Depends on:** M06 (`mvp-done`).
- **Goal:** Replace M00 synthetic showcase assets on `README.md` and GitHub Pages with real `UrbanNav-HK Medium-Urban-1` (Tsim Sha Tsui) benchmark figures, Rerun 3D `.rrd`/JSON replay bundle, a 6-page IEEE-style technical report, 10-slide deck, and 75-second MP4 demo reel (`D14`).

## MVP Exit Gate
- [x] Real-data Stanford 2×2 diagram (`docs/assets/m06_stanford_grid.svg`), error-vs-HPL & detection-delay plot (`docs/assets/m07_error_hpl_delay.svg`), ablation matrix, failure modes, and ROC/calibration SVGs published in `docs/assets/`.
- [x] README & Pages hero GIF updated to real `UrbanNav-HK Medium-Urban-1` (Tsim Sha Tsui) replay (`docs/assets/urbannav_replay_demo.gif`, `< 2.0 MB`) with growing HPL ring, error-vs-HPL timeline, and live polar skyplot. *(Mong Kok / Harsh-Urban-1 remains held out in `test`, `I6`.)*
- [x] 6-page IEEE-style technical report (`report/fgo_integrity_report.tex`, `report/Makefile`, gitignored vector PDF `runs/m07_release/fgo_integrity_report_6p.pdf`).
- [x] 10-slide deck (`slides/fgo_integrity_slides.md`, gitignored 16:9 PDF `runs/m07_release/fgo_integrity_slides_10p.pdf`).
- [x] Automated `I6`/`I7` clean-room license & artifact audit (`scripts/audit_licenses.py`, `docs/LICENSE_AUDIT.md`) passing with `0` violations.
- [x] 75-second `1280×720` H.264 MP4 demo reel (`runs/m07_release/fgo_integrity_demo_75s.mp4`, exact `75.0 s`, `1125` frames @ `15 fps`).
- [x] Rerun exporter (`scripts/export_m07_rerun.py`) producing zero-dependency 3D JSON bundle (`runs/m07_release/urbannav_medium_rerun_bundle.json`) and native `.rrd` when `rerun-sdk` is installed.

## Stretch Goals
- [ ] Embed interactive Rerun web viewer (`.rrd`) on GitHub Pages (requires `rerun-sdk` + hosted `.rrd`).
- [x] Evaluate frozen `M3_hybrid` weights on locked `UrbanNav-HK Harsh-Urban-1` (Mong Kok, `I6`, `D16`), plus Whampoa `Deep-Urban-1` (`I6`) & Tokyo Shinjuku (`D17`).

## Pre-Public Cleanup & `v1.0.0` Release Checklist
- [x] Untrack internal `deep_research/` notes (`git rm -r --cached deep_research/` + `.gitignore`; local copies retained on disk) and remove stale links from `SPEC.md` / `AGENTS.md`.
- [x] `uv run --no-sync python scripts/audit_licenses.py --check-public-ready` passes with zero `I6`/`I7` violations and zero pre-public notices.
- [x] Confirm `LICENSE`, `CITATION.cff`, `pyproject.toml`, `uv.lock` (`uv lock --offline --check` PASS), and ROS 2 `package.xml` bumped to `1.0.0`.
- [x] Optionally replace `parametric_escape_hatch` `jt25_*` profiles (`D11`) with raw FGI Jammertest 2025 SBF/RINEX data. *(Closed in `D16` via `scripts/calibrate_jt25_real.py`.)*
- [x] Annotated tag `v1.0.0` created locally (not pushed to remote; flip visibility manually when ready).
