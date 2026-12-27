from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create minimal synthetic bench_dir, gt_tum, and trace_csv fixtures."""
    bench_dir = tmp_path / "bench"
    runs_dir = bench_dir / "runs"
    runs_dir.mkdir(parents=True)
    gt_tum = tmp_path / "gt_enu.tum"
    trace_csv = tmp_path / "m02_trace.csv"

    n = 40
    t0 = 1621218775.0
    gt_lines = []
    trace_lines = ["SAT_FRAME,tx"]
    for i in range(n):
        t = t0 + i * 5.0
        gt_lines.append(f"{t:.6f} {i * 2.0:.4f} {math.sin(i * 0.2) * 3.0:.4f} 0.0 0 0 0 1")
        for prn, el, az, cn0 in ((9, 0.9, 1.2, 38.0), (16, 0.5, 2.8, 30.0), (21, 0.3, 4.5, 24.0)):
            cols = (
                ["OBS", f"{t:.6f}", "0", str(prn), "0"]
                + ["0.0"] * 14
                + [
                    f"{cn0:.1f}",
                    f"{el:.4f}",
                    f"{az:.4f}",
                    "0" if prn != 21 else "1",
                ]
            )
            trace_lines.append(",".join(cols))

    gt_tum.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    trace_csv.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")

    for variant, err_scale, hpl_base in (
        ("m0_l2", 3.5, 0.0),
        ("m1_robust", 1.8, 0.0),
        ("m2_araim", 2.6, 3.2),
        ("m3_hybrid", 1.1, 10.5),
    ):
        rows = []
        for i in range(n):
            t = t0 + i * 5.0
            in_atk = 150.0 <= i * 5.0 <= 200.0
            err = err_scale * (1.8 if in_atk else 1.0)
            hpl = hpl_base * (1.2 if in_atk else 1.0) if hpl_base > 0 else 0.0
            pe = hpl * 0.70710678
            pn = hpl * 0.70710678
            rows.append(
                json.dumps(
                    {
                        "t": t,
                        "epoch": i,
                        "variant": variant,
                        "pos_enu": [i * 2.0 + err, math.sin(i * 0.2) * 3.0, 0.0],
                        "hpl_m": hpl,
                        "vpl_m": hpl * 1.2,
                        "hpl_unscaled_m": hpl / 1.3259 if variant == "m3_hybrid" else hpl,
                        "hpl_floor_m": 6.0 if variant == "m3_hybrid" else 0.0,
                        "vpl_unscaled_m": hpl,
                        "vpl_floor_m": 8.0 if variant == "m3_hybrid" else 0.0,
                        "pl_e_m": pe,
                        "pl_n_m": pn,
                        "pl_u_m": hpl * 1.2,
                        "chi2_stat": 4.0,
                        "max_ss_ratio": 0.6,
                        "mean_sigma_pr_m": 5.0,
                        "max_p_fault": 1e-4,
                        "alert": in_atk and variant in {"m2_araim", "m3_hybrid"},
                        "available": hpl <= 15.0,
                        "bias_frozen": in_atk,
                        "num_excluded_fde": 1 if in_atk else 0,
                        "num_pr": 9,
                        "num_doppler": 9,
                        "clock_reset": False,
                    }
                )
            )
        (runs_dir / f"tier1__gradual_pulloff__s42__{variant}.jsonl").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )

    t2_rows = []
    for sc in ("broadband_jam", "swept_jam", "jt25_broadband_ramp", "gradual_pulloff"):
        for v, hpl_m, dly in (("m2_araim", 3.0, 5.0), ("m3_hybrid", 11.5, 14.0)):
            t2_rows.append(
                {
                    "scenario": sc,
                    "variant": v,
                    "med_hpl_m_median": hpl_m,
                    "med_hpl_m_mean": hpl_m,
                    "detection_delay_s_mean": dly,
                    "detection_delay_s_ci95_lo": max(0.0, dly - 2.0),
                    "detection_delay_s_ci95_hi": dly + 2.0,
                }
            )
    (bench_dir / "summary_tier1.json").write_text("[]", encoding="utf-8")
    (bench_dir / "summary_tier2_20seed.json").write_text(json.dumps(t2_rows), encoding="utf-8")
    (bench_dir / "summary_tier3_failure_modes.json").write_text("[]", encoding="utf-8")
    (bench_dir / "manifest_i8.json").write_text(
        json.dumps({"metadata": {"all_invariants_passed": True}}), encoding="utf-8"
    )
    return bench_dir, gt_tum, trace_csv


def test_license_audit_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_licenses.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "AUDIT PASS" in proc.stdout


def test_export_m07_rerun_json_bundle_synthetic(tmp_path: Path) -> None:
    bench_dir, gt_tum, trace_csv = _write_synthetic_fixture(tmp_path)
    out_json = tmp_path / "bundle.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "export_m07_rerun.py"),
            "--bench-dir",
            str(bench_dir),
            "--gt-tum",
            str(gt_tum),
            "--trace-csv",
            str(trace_csv),
            "--export-json-bundle",
            str(out_json),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    bundle = json.loads(out_json.read_text(encoding="utf-8"))
    assert bundle["schema"] == "fgo_integrity_rerun_bundle_v1"
    assert bundle["n_epochs"] == 40
    assert "m3_hybrid" in bundle["trajectories"]
    assert len(bundle["frames_step5"]) == 8
    fr0 = bundle["frames_step5"][0]
    assert len(fr0["hpl_ring_m3_enu"]) == 36
    assert len(fr0["sats"]) == 3
    ux, uy, uz = fr0["sats"][0]["los_enu"]
    assert abs(math.sqrt(ux * ux + uy * uy + uz * uz) - 1.0) < 1e-3


def test_build_m07_deliverables_svg_synthetic(tmp_path: Path) -> None:
    bench_dir, gt_tum, trace_csv = _write_synthetic_fixture(tmp_path)
    assets_dir = tmp_path / "assets"
    env = dict(os.environ, MPLCONFIGDIR="/tmp/matplotlib")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_m07_deliverables.py"),
            "--bench-dir",
            str(bench_dir),
            "--gt-tum",
            str(gt_tum),
            "--trace-csv",
            str(trace_csv),
            "--assets-dir",
            str(assets_dir),
            "--release-dir",
            str(tmp_path / "release"),
            "--skip-video",
            "--skip-pdfs",
            "--skip-gif",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    svg_path = assets_dir / "m07_error_hpl_delay.svg"
    assert svg_path.exists()
    content = svg_path.read_text(encoding="utf-8")
    assert "<svg" in content
    assert "</svg>" in content


def test_latex_report_citations_exist_in_bib() -> None:
    tex = (ROOT / "report" / "fgo_integrity_report.tex").read_text(encoding="utf-8")
    bib = (ROOT / "papers" / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    cited_keys: set[str] = set()
    for match in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in match.split(","):
            cited_keys.add(k.strip())
    assert len(cited_keys) >= 8
    missing = sorted(cited_keys - bib_keys)
    assert not missing, f"Missing BibTeX keys: {missing}"


def test_slides_deck_has_exact_ten_slides() -> None:
    raw = (ROOT / "slides" / "fgo_integrity_slides.md").read_text(encoding="utf-8")
    parts = raw.split("---", 2)
    assert len(parts) == 3, "Expected YAML frontmatter enclosed by ---."
    body = parts[2]
    slides = [s for s in re.split(r"(?m)^---\s*$", body) if s.strip()]
    assert len(slides) == 10


def _collect_nav_files(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, str):
        found.append(node)
    elif isinstance(node, list):
        for item in node:
            found.extend(_collect_nav_files(item))
    elif isinstance(node, dict):
        for val in node.values():
            found.extend(_collect_nav_files(val))
    return found


def test_mkdocs_nav_and_markdown_links_resolve() -> None:
    mkdocs_cfg = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    docs_dir = ROOT / "docs"
    for rel in _collect_nav_files(mkdocs_cfg["nav"]):
        assert (docs_dir / rel).exists(), f"Missing mkdocs nav page: docs/{rel}"

    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    md_files = [ROOT / "README.md", *sorted(docs_dir.rglob("*.md"))]
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        in_docs = md.resolve().is_relative_to(docs_dir.resolve())
        for raw_target in link_re.findall(text):
            target = raw_target.strip().split()[0].split("#")[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            assert resolved.exists(), f"Broken link in {md.relative_to(ROOT)}: {raw_target}"
            if in_docs:
                assert resolved.is_relative_to(docs_dir.resolve()), (
                    f"Link escapes docs/ in {md.relative_to(ROOT)}: {raw_target}"
                )
