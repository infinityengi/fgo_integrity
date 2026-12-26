# Synthetic Verification Results (`M00`)

!!! note "Honest Scope"
    All plots below come from the pure-Python analytical simulation in `src/fgo_integrity/synthetic_sim.py`. They verify the **mathematics and software invariants** (`I2`, `I3`, `I4`, `I5`, `I8`) ahead of real UrbanNav-HK and FGI Jammertest 2025 evaluations (`M01–M06`).

## 1. Gradual Velocity-Matched Spoofing Pull-Off (Seed 42)

![3-panel synthetic gradual spoofing verification](assets/synthetic_spoof_demo.svg)

- **Scenario:** 80-epoch 3D urban loop (1 Hz, 9 MEO satellites, clock bias/drift, odometry priors, multipath burst on clean segment). A gradual velocity-matched ramp (`1.6 m/s`) is injected on mid-elevation satellite #2 over `t in [28, 60] s`.
- **Observed behavior:**
  - `M0_l2` (no FDE) follows the spoofed range and drifts substantially off trajectory.
  - `M2_araim` (pure L2 Gaussian + Woodbury SS-FDE) detects the separation, excludes the faulty satellite, and maintains tight radial `HPL` bounding.
  - `M3_hybrid` (monotone-clamped uncertainty & fault-prior aid + `s = 1.05`) demonstrates the exact interface contract (`PL_M3 >= PL_floor`).

## 2. Multi-Seed Synthetic Stanford Integrity Preview

![2-panel synthetic Stanford diagram preview](assets/stanford_synthetic_preview.svg)

25 independent synthetic seeds (2,000 total epochs) illustrating the Stanford zone layout (`Nominal`, `Unavailable`, `MI`, `HMI`) that `M06` will populate using real UrbanNav-HK & Jammertest-calibrated runs.

## 3. Reproducing Locally

```bash
uv run python -m fgo_integrity.cli smoke --seed 42
uv run python scripts/generate_portfolio_assets.py
```
