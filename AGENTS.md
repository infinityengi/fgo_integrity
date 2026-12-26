# `AGENTS.md` — Repository Working Policy

## Start here (every session)

1. Read [`SPEC.md`](SPEC.md) (authoritative math, corrected GTSAM/ARAIM equations, and hard invariants `I1–I8`) and [`docs/roadmap/EXECUTION_PLAN.md`](docs/roadmap/EXECUTION_PLAN.md) (the active **Ledger**, **Escape Hatches**, and **Anti-stall operating rules**). Do not re-audit `deep_research/` unless checking bibliography or historical design context.
2. Read `HANDOFF.md` (gitignored, short) if present for the previous session's notes.
3. Work the first eligible `todo` row in `EXECUTION_PLAN.md`. **Blocked is not stop:** if a task hits a dataset quirk, GTSAM API mismatch, or metric shortfall after **two distinct fix attempts**, activate the milestone's documented **Escape Hatch** (or mark `blocked-data` / `blocked-agent` with one clear sentence) and move to the next eligible lane.
4. [`docs/roadmap/STATUS.md`](docs/roadmap/STATUS.md) is the single milestone board (`todo` -> `in-progress` -> `mvp-done` -> `verified`). Only promote a milestone to `verified` with reproducible evidence on real datasets.

## Authoritative Document Precedence

1. `SPEC.md` (wins on math, APIs, frames, and invariants)
2. `docs/design/decisions.md` (wins on recorded engineering pivots and escape-hatch activations)
3. `deep_research/02_blueprint_review_errata_and_data_plan.md` (authoritative errata over v1.0)
4. `deep_research/01_blueprint_v1.md` (original background blueprint; read-only archive)

## Policy

- **Commit identity & message policy:** Use author and committer name `Om Prakash Sahu` and email `op.rksahu@gmail.com` (`infinityengi` where a GitHub username is required). **Never** include `Co-authored-by:` or any AI/tool trailers in commit messages.
- **Clean-room & license rule (Invariant `I7`):** This repository is **Apache-2.0**. Never vendor, copy, or link GPL-licensed code (`GVINS`, `gnss_comm`, `IC-GVINS`, `FAST-LIO2`, `GLIO`, `evo` Python API). CLI-only or separate-container boundaries apply. Do not copy code from RWTH IRT's `gnssFGO`; `fgo_integrity` is an independent discrete fixed-lag architecture.
- **No dataset commits (Invariant `I6`):** Never commit raw/processed GNSS logs, bags, PDFs, or model checkpoints larger than test fixtures. Only commit manifest YAML/URLs under `data/` and BibTeX/summaries under `papers/`.
- **Honest scientific reporting:** Never present synthetic or simulation results as real-world validation or safety certification. Never weaken a test threshold or hide a failed/missing run to make a table look better—record negative or partial results transparently and document pivots in `docs/design/decisions.md`.
- **Civil use only:** Observable-level defensive integrity research only; no RF signal generation, jamming transmission, or spoofer-evasion optimization.
- **Disabled global skills (`D9`):** Do not invoke the unrelated global skills listed in `.github/copilot/settings.json` (`disabledSkills`) in this repository—especially `robot-data-quality` (teleop manipulation `forge` datasets, not GNSS/IMU `.mcap` pipelines) and `navigation` (Nav2, not GNSS/IMU ARAIM localization). Keep `ros2`, `docker-ros2-development`, `robotics-testing`, `matplotlib`, `robot-perception`, `handoff`, and core planning/doc skills active.
