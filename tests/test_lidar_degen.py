from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_trace_and_tum(tmp_path: Path) -> tuple[Path, Path]:
    trace_in = tmp_path / "trace_in.csv"
    tum = tmp_path / "odom.tum"
    t0 = 1000.0
    t_lines = ["ORIGIN,0,0,0", "SAT_FRAME,tx"]
    g_lines = []
    for k in range(12):
        t = t0 + float(k)
        yaw = 0.1 * k
        q = Rotation.from_euler("z", yaw).as_quat()
        g_lines.append(
            f"{t:.6f} {k * 2.0:.6f} {math.sin(k * 0.2):.6f} 0.0 "
            f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}"
        )
        obs = [
            "OBS",
            f"{t:.6f}",
            "0",
            "1",
            "0",
            "22000000",
            "0",
            "1e7",
            "1e7",
            "1e7",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "2.0",
            "0.2",
            "40",
            "0.8",
            "1.0",
            "0",
        ]
        t_lines.append(",".join(obs))
    trace_in.write_text("\n".join(t_lines) + "\n", encoding="utf-8")
    tum.write_text("\n".join(g_lines) + "\n", encoding="utf-8")
    return trace_in, tum


def test_extract_kiss_icp_deltas_deterministic_and_degen_window(tmp_path: Path) -> None:
    trace_in, tum = _make_synthetic_trace_and_tum(tmp_path)
    out_a = tmp_path / "out_a.csv"
    out_b = tmp_path / "out_b.csv"
    for out in (out_a, out_b):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "extract_kiss_icp_deltas.py"),
                "--trace-in",
                str(trace_in),
                "--trace-out",
                str(out),
                "--tum-odom",
                str(tum),
                "--seed",
                "7",
                "--trans-noise-m",
                "0.0",
                "--rot-noise-rad",
                "0.0",
                "--degen-window",
                "4.0,7.0",
                "--degen-bias-mps",
                "8.0",
                "--degen-eig",
                "5.0",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")
    # Ensure LIDAR rows are interleaved inline right next to matching OBS epoch.
    last_obs_ts = None
    for ln in out_a.read_text(encoding="utf-8").splitlines():
        if ln.startswith("OBS,"):
            last_obs_ts = float(ln.split(",")[1])
        elif ln.startswith("LIDAR,"):
            assert last_obs_ts is not None
            assert abs(float(ln.split(",")[1]) - last_obs_ts) < 1e-6

    lidar_rows = [
        ln.split(",")
        for ln in out_a.read_text(encoding="utf-8").splitlines()
        if ln.startswith("LIDAR,")
    ]
    assert len(lidar_rows) == 11
    degen_rows = [r for r in lidar_rows if float(r[9]) < 50.0]
    nom_rows = [r for r in lidar_rows if float(r[9]) >= 50.0]
    assert len(degen_rows) == 4  # relative t = 4, 5, 6, 7 s
    assert len(nom_rows) == 7
    # Check SE(3) composition recovers body-frame step magnitude (~2 m) on nominal rows.
    assert abs(float(nom_rows[0][2]) - 2.0) < 0.1
    # Check degenerate rows received +8 m/s * 1 s bias on delta_x.
    assert np.mean([float(r[2]) for r in degen_rows]) > 8.0
