# Getting Started

## 1. Host Setup (Python Reference Engine, Tests & Visuals)

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/infinityengi/fgo_integrity.git
cd fgo_integrity

uv sync --extra dev --extra viz --extra docs
make verify-host
make demo
```

Expected behavior:
- `make verify-host` runs `ruff check`, `ruff format --check`, strict `mypy`, and `pytest -q` (Woodbury exactness `< 1e-10`, radial HPL monotonicity, 1,000 adversarial ML clamp tests, and deterministic spoofing smoke test).
- `make demo` outputs a JSON summary comparing `M0_l2`, `M2_araim`, and `M3_hybrid` on the analytical 3D urban loop with injected gradual spoofing pull-off.

## 2. Regenerating Visuals & Local Docs

```bash
make assets   # writes SVGs + spoof_replay_demo.gif to docs/assets/
make docs     # builds static site strictly with zensical
```

## 3. ROS 2 Jazzy + GTSAM 4.3.0 Container (for `M02+`)

```bash
make docker-build
```

Dataset links and preprocessing instructions (no automatic downloads) are documented in [Dataset Registry](research/datasets.md).
