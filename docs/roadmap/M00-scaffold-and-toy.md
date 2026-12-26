# M00 — Repo Scaffold, Synthetic 3D ARAIM Engine & Portfolio Visuals

- **Status:** `mvp-done`
- **Goal:** Establish the clean-room Apache-2.0 repository, lock the corrected `SPEC.md` and progressive roadmap, verify the core Woodbury/ARAIM/clamping math in pure Python, and publish portfolio-ready visuals + GitHub Pages (`zensical`) + CI on Day 1.

## MVP Exit Gate
- [x] `deep_research/`, `papers/`, `data/` (links only — zero downloads), `ros2_ws/`, `docker/`, `slurm/` laid out.
- [x] `SPEC.md` incorporates all 7 critical errata from `deep_research/02_blueprint_review_errata_and_data_plan.md`.
- [x] `pytest` passes: Woodbury vs full inverse `< 1e-10` (`I2`), radial `HPL == hypot(PL_E, PL_N)` (`I4`), adversarial ML clamps (`I3`, `I5`), synthetic spoofing smoke (`I8`).
- [x] 4 vector SVGs + animated GIF generated cleanly and honestly labeled as synthetic verification.
- [x] `zensical build --strict`, `ruff`, `mypy` pass locally and in GitHub Actions.

## Stretch Goals
- [ ] Optional interactive `.rrd` web viewer snapshot hosted on GitHub Pages.
