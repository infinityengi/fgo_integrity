# Contributing to `fgo_integrity`

Thank you for your interest in contributing to `fgo_integrity`! This project is licensed under **Apache-2.0** and maintains strict clean-room, reproducibility, and scientific honesty standards.

## Hard Rules (Non-Negotiable)

1. **Apache-2.0 Clean-Room Boundary (Invariant `I7`):**
   - Never vendor, copy, translate, or link GPL-licensed code (including `GVINS`, `gnss_comm`, `IC-GVINS`, `FAST-LIO2`, `GLIO`, or the `evo` Python API).
   - Never copy code from RWTH IRT's continuous-time `gnssFGO`; `fgo_integrity` is an independent discrete fixed-lag architecture.
2. **No Raw Datasets or Large Binaries (Invariant `I6`):**
   - Never commit raw GNSS/IMU/LiDAR bags, RINEX logs, model checkpoints (`.onnx`), PDFs, MP4s, or large JSONL/Parquet dumps. Only commit manifest URLs/metadata under `data/`, BibTeX under `papers/`, and lightweight vector SVGs / compressed hero GIFs under `docs/assets/`.
3. **Never Weaken Invariants or Hide Negative Results:**
   - Hard invariants `I1–I8` (see [`SPEC.md`](SPEC.md)) must never be relaxed to make a test pass.
   - Report negative findings, failure modes, and OOD limitations transparently.
4. **Civil Defensive Scope Only:**
   - Observable-level defensive integrity monitoring research only; no RF signal generation, jamming transmission, or spoofer-evasion optimization.

## Development Workflow

```bash
uv sync --extra dev --extra viz --extra data --extra docs
MPLCONFIGDIR=/tmp/matplotlib make verify-host          # ruff check + format + mypy (strict) + pytest
uv run --no-sync python scripts/audit_licenses.py      # I6/I7 clean-room hygiene check
make docs                                              # strict Zensical docs build
```

For C++20 / ROS 2 Jazzy changes under `ros2_ws/src/`, verify `colcon build` and `ctest` inside the Docker image built from [`docker/Dockerfile`](docker/Dockerfile).

## Pull Requests

- Keep PRs focused, well-typed (`mypy --strict` clean for `src/fgo_integrity/`), and covered by deterministic unit tests (`I8`).
- Document architectural decisions or escape hatches in [`docs/design/decisions.md`](docs/design/decisions.md).
