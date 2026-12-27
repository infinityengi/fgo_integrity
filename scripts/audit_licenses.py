#!/usr/bin/env python3
"""Automated clean-room license (I7) and committed-artifact (I6) auditor.

Usage:
    uv run --no-sync python scripts/audit_licenses.py
    uv run --no-sync python scripts/audit_licenses.py --check-public-ready
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODE_ROOTS = ("src/", "ros2_ws/src/", "scripts/", "tests/", "docker/", "hpc/", "configs/")
FORBIDDEN_DATA_PREFIXES = (
    "runs/",
    "data/raw/",
    "data/mcap/",
    "data/processed/",
    "artifacts/models/",
)
FORBIDDEN_EXTS = {
    ".bag",
    ".mcap",
    ".obs",
    ".nav",
    ".rnx",
    ".ubx",
    ".sbf",
    ".parquet",
    ".onnx",
    ".rrd",
    ".mp4",
    ".pdf",
    ".tum",
}
GPL_HEADER_PATTERNS = (
    re.compile(r"GNU General Public License", re.IGNORECASE),
    re.compile(r"GNU Lesser General Public License", re.IGNORECASE),
    re.compile(r"GNU Affero", re.IGNORECASE),
)
# Code-level import/include/dependency patterns for quarantined packages.
QUARANTINED_PATTERNS = (
    re.compile(r"(?:^|\n)\s*(?:from\s+evo(?:\.|\s+import)|import\s+evo\b)"),
    re.compile(
        r"#\s*include\s*[<\"](?:gnss_comm|gvins|ic_gvins|fast_lio|glio|gnssFGO|gnssfgo)[/\"]",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\n)\s*(?:from|import)\s+(?:gnss_comm|gvins|ic_gvins|fast_lio|glio|gnssfgo)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"<(?:depend|build_depend|exec_depend|test_depend)>\s*(?:gnss_comm|gvins|ic_gvins|fast_lio|glio|gnssfgo)\s*</",
        re.IGNORECASE,
    ),
    re.compile(
        r"find_package\s*\(\s*(?:gnss_comm|gvins|ic_gvins|fast_lio|glio|gnssfgo)\b", re.IGNORECASE
    ),
)
MAX_TRACKED_BYTES = 5 * 1024 * 1024
MAX_GIF_BYTES = 2_500_000


def list_tracked_files(root: Path) -> list[str]:
    """Return tracked repository paths via ``git ls-files``, with walk fallback."""
    try:
        out = subprocess.check_output(
            ["git", "ls-files"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        files: list[str] = []
        skip_dirs = {".git", ".venv", "__pycache__", "runs", "site", "node_modules"}
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if any(part in skip_dirs for part in p.relative_to(root).parts):
                continue
            files.append(rel)
        return sorted(files)


def audit_i7(root: Path, tracked: list[str]) -> list[str]:
    """Check Apache-2.0 metadata and zero GPL / quarantined code imports."""
    errors: list[str] = []

    lic = root / "LICENSE"
    if not lic.exists():
        errors.append("[I7] Missing LICENSE file.")
    else:
        txt = lic.read_text(encoding="utf-8", errors="ignore")
        if "Apache License" not in txt or "Version 2.0" not in txt:
            errors.append("[I7] LICENSE does not appear to be Apache License Version 2.0.")

    cff = root / "CITATION.cff"
    if cff.exists() and "Apache-2.0" not in cff.read_text(encoding="utf-8", errors="ignore"):
        errors.append("[I7] CITATION.cff does not declare Apache-2.0.")

    pyproj = root / "pyproject.toml"
    if pyproj.exists() and 'license = "Apache-2.0"' not in pyproj.read_text(
        encoding="utf-8", errors="ignore"
    ):
        errors.append('[I7] pyproject.toml does not declare license = "Apache-2.0".')

    for pkg_xml in sorted((root / "ros2_ws" / "src").glob("*/package.xml")):
        content = pkg_xml.read_text(encoding="utf-8", errors="ignore")
        if "<license>Apache-2.0</license>" not in content:
            rel = pkg_xml.relative_to(root).as_posix()
            errors.append(f"[I7] {rel} does not declare <license>Apache-2.0</license>.")

    for rel in tracked:
        if rel == "scripts/audit_licenses.py" or not rel.startswith(CODE_ROOTS):
            continue
        p = root / rel
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pat in GPL_HEADER_PATTERNS:
            if pat.search(text):
                errors.append(f"[I7] GPL/LGPL/AGPL header match ({pat.pattern}) in {rel}")
        for pat in QUARANTINED_PATTERNS:
            if pat.search(text):
                errors.append(f"[I7] Quarantined dependency/import match in {rel}")

    return errors


def audit_i6(root: Path, tracked: list[str]) -> list[str]:
    """Check zero committed raw datasets, large binaries, or HANDOFF.md."""
    errors: list[str] = []
    for rel in tracked:
        p = root / rel
        if rel == "HANDOFF.md":
            errors.append("[I6] HANDOFF.md must never be tracked.")
        for pref in FORBIDDEN_DATA_PREFIXES:
            if rel.startswith(pref) and not rel.endswith(".gitkeep"):
                errors.append(f"[I6] Forbidden tracked artifact under {pref}: {rel}")
        if not rel.startswith("tests/fixtures/") and Path(rel).suffix.lower() in FORBIDDEN_EXTS:
            errors.append(f"[I6] Forbidden tracked binary/data extension: {rel}")
        if p.is_file():
            sz = p.stat().st_size
            if sz > MAX_TRACKED_BYTES:
                errors.append(f"[I6] Tracked file exceeds 5 MB ({sz} bytes): {rel}")
            if rel.startswith("docs/assets/") and rel.endswith(".gif") and sz > MAX_GIF_BYTES:
                errors.append(f"[I6] GIF exceeds 2.5 MB ({sz} bytes): {rel}")
    return errors


def check_public_ready(tracked: list[str]) -> list[str]:
    """Report optional pre-public cleanup reminders without failing CI."""
    notes: list[str] = []
    dr = [r for r in tracked if r.startswith("deep_research/")]
    if dr:
        notes.append(
            f"[PRE-PUBLIC] {len(dr)} file(s) under deep_research/ are still tracked; untrack before flipping repo public."
        )
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit I6 (no datasets/binaries) and I7 (Apache-2.0 clean-room)."
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check-public-ready", action="store_true")
    args = parser.parse_args()

    tracked = list_tracked_files(args.root)
    violations = audit_i7(args.root, tracked) + audit_i6(args.root, tracked)

    if violations:
        print(f"AUDIT FAILED: {len(violations)} violation(s) found:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        sys.exit(1)

    print(f"AUDIT PASS: {len(tracked)} tracked files checked — 0 I6 violations, 0 I7 violations.")
    if args.check_public_ready:
        notes = check_public_ready(tracked)
        if notes:
            print("Pre-public checklist notices:")
            for n in notes:
                print(f"  - {n}")
        else:
            print("Pre-public checklist: clean.")


if __name__ == "__main__":
    main()
